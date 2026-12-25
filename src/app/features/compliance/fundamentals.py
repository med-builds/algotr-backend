"""Adapters converting EODHD and SEC EDGAR XBRL fundamentals into Shariah snapshots."""

import math
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any

import sqlalchemy as sa
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from sqlalchemy.engine import Connection

from app.core.tables import daily_bars
from app.features.compliance import standards, verdicts
from app.features.compliance.standards import (
    FundamentalsSnapshot,
    ShariahVerdict,
    StandardName,
)

SECTOR_ACTIVITY_MAP: dict[str, str] = {
    "financial services": "conventional_finance",
    "banks": "conventional_finance",
    "insurance": "conventional_insurance",
    "tobacco": "tobacco",
    "beverages - brewers": "alcohol",
    "beverages - wineries & distilleries": "alcohol",
    "gambling": "gambling",
    "resorts & casinos": "gambling",
    "aerospace & defense": "weapons",
}

_ANNUAL_MIN_DAYS = 330
_ANNUAL_MAX_DAYS = 400
_FLOW_END_SLACK_DAYS = 185
_CLOSE_MAX_AGE_DAYS = 30

_XbrlFact = tuple[date, date, date | None, str, float]


def _num(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if parsed >= 0.0 else 0.0


def _latest_period(section: Mapping[str, Any]) -> dict[str, Any]:
    if not section:
        return {}
    key = max(section.keys())
    row = section[key]
    return dict(row) if isinstance(row, Mapping) else {}


def _activities_from_general(general: Mapping[str, Any]) -> frozenset[str]:
    found: set[str] = set()
    for field in ("Sector", "Industry", "GicSector", "GicIndustry"):
        raw = str(general.get(field) or "").strip().lower()
        mapped = SECTOR_ACTIVITY_MAP.get(raw)
        if mapped:
            found.add(mapped)
    return frozenset(found)


def from_eodhd(
    symbol: str,
    payload: Mapping[str, Any],
    *,
    as_of: date,
    standard: StandardName = "AAOIFI_21",
) -> FundamentalsSnapshot:
    """Build a `FundamentalsSnapshot` from an EODHD fundamentals JSON response."""
    general = payload.get("General") or {}
    highlights = payload.get("Highlights") or {}
    financials = payload.get("Financials") or {}
    balance = _latest_period((financials.get("Balance_Sheet") or {}).get("quarterly") or {})
    income = _latest_period((financials.get("Income_Statement") or {}).get("quarterly") or {})

    debt = _num(balance.get("shortLongTermDebtTotal")) or (
        _num(balance.get("shortTermDebt")) + _num(balance.get("longTermDebt"))
    )
    cash = _num(balance.get("cashAndShortTermInvestments")) or _num(balance.get("cash"))
    receivables = _num(balance.get("netReceivables"))
    revenue = _num(income.get("totalRevenue")) or _num(highlights.get("RevenueTTM"))
    impure_income = _num(income.get("interestIncome"))

    if standard == "MSCI_ISLAMIC":
        denominator = _num(balance.get("totalAssets"))
    else:
        denominator = _num(highlights.get("MarketCapitalization"))

    if denominator <= 0.0:
        raise ValueError(f"{symbol}: missing positive denominator for {standard} screening")

    return FundamentalsSnapshot(
        symbol=symbol.upper(),
        as_of=as_of,
        total_revenue=revenue,
        impure_income=impure_income,
        interest_bearing_debt=debt,
        cash_and_interest_securities=cash,
        accounts_receivable=receivables,
        denominator_value=denominator,
        activities=_activities_from_general(general),
    )


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _xbrl_rows(
    namespace: Mapping[str, Any],
    tag: str,
    *,
    unit: str = "USD",
    as_of: date,
    allow_negative: bool = False,
) -> list[_XbrlFact]:
    node = namespace.get(tag)
    if not isinstance(node, Mapping):
        return []
    raw_rows = (node.get("units") or {}).get(unit) or []
    found: list[_XbrlFact] = []
    for item in raw_rows:
        if not isinstance(item, Mapping):
            continue
        end_date = _parse_date(item.get("end"))
        filed_date = _parse_date(item.get("filed"))
        if end_date is None or filed_date is None:
            continue
        if end_date > as_of or filed_date > as_of:
            continue
        try:
            raw_val = float(item["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(raw_val):
            continue
        value = raw_val if allow_negative else (raw_val if raw_val >= 0.0 else 0.0)
        start_date = _parse_date(item.get("start"))
        accn = str(item.get("accn") or "")
        found.append((end_date, filed_date, start_date, accn, value))
    return found


def _latest_fact(rows: list[_XbrlFact]) -> _XbrlFact | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (row[0], row[1], row[3]))


def _latest_at_end(rows: list[_XbrlFact], end_date: date) -> _XbrlFact | None:
    matching = [row for row in rows if row[0] == end_date]
    return _latest_fact(matching)


def _latest_xbrl_usd(us_gaap: Mapping[str, Any], *tags: str, as_of: date) -> _XbrlFact | None:
    candidates: list[_XbrlFact] = []
    for priority, tag in enumerate(tags):
        fact = _latest_fact(_xbrl_rows(us_gaap, tag, unit="USD", as_of=as_of))
        if fact is not None:
            # Keep tag preference as tie-breaker only when end & filed match.
            candidates.append(
                (fact[0], fact[1], fact[2], f"{len(tags) - priority:02d}:{fact[3]}", fact[4])
            )
    if not candidates:
        return None
    return max(candidates, key=lambda row: (row[0], row[1], row[3]))


def _extract_edgar_debt(us_gaap: Mapping[str, Any], *, as_of: date) -> tuple[float, date | None]:
    candidates: list[tuple[date, int, date, float]] = []

    combined = _latest_fact(
        _xbrl_rows(us_gaap, "DebtLongtermAndShorttermCombinedAmount", unit="USD", as_of=as_of)
    )
    if combined is not None:
        candidates.append((combined[0], 3, combined[1], combined[4]))

    noncurrent_rows = _xbrl_rows(us_gaap, "LongTermDebtNoncurrent", unit="USD", as_of=as_of)
    debt_current_rows = _xbrl_rows(us_gaap, "DebtCurrent", unit="USD", as_of=as_of)
    lt_current_rows = _xbrl_rows(us_gaap, "LongTermDebtCurrent", unit="USD", as_of=as_of)
    st_borrow_rows = _xbrl_rows(us_gaap, "ShortTermBorrowings", unit="USD", as_of=as_of)
    cp_rows = _xbrl_rows(us_gaap, "CommercialPaper", unit="USD", as_of=as_of)

    component_ends = {
        row[0]
        for rows in (noncurrent_rows, debt_current_rows, lt_current_rows, st_borrow_rows, cp_rows)
        for row in rows
    }
    if component_ends:
        latest_end = max(component_ends)
        used_filed: list[date] = []
        total = 0.0
        debt_curr = _latest_at_end(debt_current_rows, latest_end)
        if debt_curr is not None:
            total += debt_curr[4]
            used_filed.append(debt_curr[1])
        else:
            for comp_rows in (lt_current_rows, st_borrow_rows, cp_rows):
                comp = _latest_at_end(comp_rows, latest_end)
                if comp is not None:
                    total += comp[4]
                    used_filed.append(comp[1])
        noncurr = _latest_at_end(noncurrent_rows, latest_end)
        if noncurr is not None:
            total += noncurr[4]
            used_filed.append(noncurr[1])
        if used_filed:
            candidates.append((latest_end, 2, max(used_filed), total))

    lt_debt = _latest_fact(_xbrl_rows(us_gaap, "LongTermDebt", unit="USD", as_of=as_of))
    if lt_debt is not None:
        candidates.append((lt_debt[0], 1, lt_debt[1], lt_debt[4]))

    if not candidates:
        return 0.0, None
    best = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    return best[3], best[2]


def _extract_edgar_cash(us_gaap: Mapping[str, Any], *, as_of: date) -> tuple[float, date | None]:
    candidates: list[tuple[date, int, date, float]] = []

    noncurrent_mkt_rows = _xbrl_rows(
        us_gaap, "MarketableSecuritiesNoncurrent", unit="USD", as_of=as_of
    )
    combined = _latest_fact(
        _xbrl_rows(us_gaap, "CashCashEquivalentsAndShortTermInvestments", unit="USD", as_of=as_of)
    )
    if combined is not None:
        total = combined[4]
        filed = combined[1]
        noncurr = _latest_at_end(noncurrent_mkt_rows, combined[0])
        if noncurr is not None:
            total += noncurr[4]
            filed = max(filed, noncurr[1])
        candidates.append((combined[0], 2, filed, total))

    cash_rows = _xbrl_rows(
        us_gaap, "CashAndCashEquivalentsAtCarryingValue", unit="USD", as_of=as_of
    )
    mkt_curr_rows = _xbrl_rows(us_gaap, "MarketableSecuritiesCurrent", unit="USD", as_of=as_of)
    st_inv_rows = _xbrl_rows(us_gaap, "ShortTermInvestments", unit="USD", as_of=as_of)
    afs_curr_rows = _xbrl_rows(
        us_gaap, "AvailableForSaleSecuritiesDebtSecuritiesCurrent", unit="USD", as_of=as_of
    )

    component_ends = {
        row[0]
        for rows in (cash_rows, mkt_curr_rows, st_inv_rows, afs_curr_rows, noncurrent_mkt_rows)
        for row in rows
    }
    if component_ends:
        latest_end = max(component_ends)
        used_filed: list[date] = []
        total = 0.0
        cash_fact = _latest_at_end(cash_rows, latest_end)
        if cash_fact is not None:
            total += cash_fact[4]
            used_filed.append(cash_fact[1])
        for curr_rows in (mkt_curr_rows, st_inv_rows, afs_curr_rows):
            curr_fact = _latest_at_end(curr_rows, latest_end)
            if curr_fact is not None:
                total += curr_fact[4]
                used_filed.append(curr_fact[1])
                break
        noncurr_fact = _latest_at_end(noncurrent_mkt_rows, latest_end)
        if noncurr_fact is not None:
            total += noncurr_fact[4]
            used_filed.append(noncurr_fact[1])
        if used_filed:
            candidates.append((latest_end, 1, max(used_filed), total))

    if not candidates:
        return 0.0, None
    best = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    return best[3], best[2]


def _duration_days(fact: _XbrlFact) -> int | None:
    if fact[2] is None:
        return None
    return (fact[0] - fact[2]).days


def _is_annual(fact: _XbrlFact) -> bool:
    days = _duration_days(fact)
    return days is not None and _ANNUAL_MIN_DAYS <= days <= _ANNUAL_MAX_DAYS


def _extract_edgar_flow_pair(
    us_gaap: Mapping[str, Any], *, as_of: date
) -> tuple[float, float, date | None]:
    revenue_tags = (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    )
    impure_tags = (
        "InterestAndDividendIncomeOperating",
        "InvestmentIncomeInterest",
        "InvestmentIncomeInterestAndDividend",
        "InterestIncomeOther",
    )

    rev_all: list[_XbrlFact] = []
    for priority, tag in enumerate(revenue_tags):
        for row in _xbrl_rows(us_gaap, tag, unit="USD", as_of=as_of):
            rev_all.append(
                (row[0], row[1], row[2], f"{len(revenue_tags) - priority:02d}:{row[3]}", row[4])
            )

    rev_annual = [row for row in rev_all if _is_annual(row)]
    rev_dated = [row for row in rev_all if row[2] is not None]
    rev_fact = _latest_fact(rev_annual) or _latest_fact(rev_dated) or _latest_fact(rev_all)

    imp_all: list[_XbrlFact] = []
    for priority, tag in enumerate(impure_tags):
        for row in _xbrl_rows(us_gaap, tag, unit="USD", as_of=as_of):
            imp_all.append(
                (row[0], row[1], row[2], f"{len(impure_tags) - priority:02d}:{row[3]}", row[4])
            )

    imp_fact: _XbrlFact | None = None
    if rev_fact is None:
        imp_annual = [row for row in imp_all if _is_annual(row)]
        imp_dated = [row for row in imp_all if row[2] is not None]
        imp_fact = _latest_fact(imp_annual) or _latest_fact(imp_dated) or _latest_fact(imp_all)
    else:
        rev_end, _, rev_start, _, _ = rev_fact
        rev_days = _duration_days(rev_fact)
        if rev_start is not None and rev_days is not None:
            comparable = [
                row
                for row in imp_all
                if (days := _duration_days(row)) is not None and abs(days - rev_days) <= 25
            ]
            exact_period = [row for row in comparable if row[2] == rev_start and row[0] == rev_end]
            same_end = [row for row in comparable if row[0] == rev_end]
            recent = [
                row for row in comparable if abs((rev_end - row[0]).days) <= _FLOW_END_SLACK_DAYS
            ]
            imp_fact = _latest_fact(exact_period) or _latest_fact(same_end) or _latest_fact(recent)
        else:
            same_end = [
                row for row in imp_all if row[0] == rev_end and (row[2] is None or _is_annual(row))
            ]
            recent = [
                row
                for row in imp_all
                if abs((rev_end - row[0]).days) <= _FLOW_END_SLACK_DAYS
                and (row[2] is None or _is_annual(row))
            ]
            imp_fact = _latest_fact(same_end) or _latest_fact(recent)

    revenue = rev_fact[4] if rev_fact is not None else 0.0
    impure = imp_fact[4] if imp_fact is not None else 0.0
    filed_dates = [f[1] for f in (rev_fact, imp_fact) if f is not None]
    return revenue, impure, max(filed_dates) if filed_dates else None


def edgar_shares_outstanding(companyfacts: Mapping[str, Any], as_of: date) -> float | None:
    """Return latest PIT shares from `dei.EntityCommonStockSharesOutstanding`."""
    dei = (companyfacts.get("facts") or {}).get("dei") or {}
    rows = [
        row
        for row in _xbrl_rows(dei, "EntityCommonStockSharesOutstanding", unit="shares", as_of=as_of)
        if row[4] > 0.0
    ]
    latest = _latest_fact(rows)
    return latest[4] if latest is not None else None


def edgar_latest_filing_date(companyfacts: Mapping[str, Any], *, as_of: date) -> date | None:
    """Return the latest SEC filing date observed in relevant XBRL facts on or before `as_of`."""
    facts = companyfacts.get("facts") or {}
    us_gaap = facts.get("us-gaap") or {}
    dei = facts.get("dei") or {}
    dates: list[date] = []
    _, debt_filed = _extract_edgar_debt(us_gaap, as_of=as_of)
    _, cash_filed = _extract_edgar_cash(us_gaap, as_of=as_of)
    _, _, flow_filed = _extract_edgar_flow_pair(us_gaap, as_of=as_of)
    for d in (debt_filed, cash_filed, flow_filed):
        if d is not None:
            dates.append(d)
    for tag in ("AccountsReceivableNetCurrent", "Assets"):
        fact = _latest_xbrl_usd(us_gaap, tag, as_of=as_of)
        if fact is not None:
            dates.append(fact[1])
    shares_fact = _latest_fact(
        _xbrl_rows(dei, "EntityCommonStockSharesOutstanding", unit="shares", as_of=as_of)
    )
    if shares_fact is not None:
        dates.append(shares_fact[1])
    return max(dates) if dates else None


def latest_verified_close(
    connection: Connection,
    symbol: str,
    *,
    as_of: date,
    stocks: StockHistoricalDataClient | None = None,
) -> tuple[float, date]:
    """Return `(close, session)` from verified `platform.daily_bars` or broker historical bars."""
    ticker = symbol.upper()
    row = connection.execute(
        sa.select(daily_bars.c.close, daily_bars.c.session)
        .where(
            daily_bars.c.symbol == ticker,
            daily_bars.c.session <= as_of,
            daily_bars.c.quality_flags == 0,
            daily_bars.c.close.is_not(None),
            daily_bars.c.close > 0,
        )
        .order_by(daily_bars.c.session.desc())
        .limit(1)
    ).one_or_none()
    if row is not None and row.close is not None:
        close_val = float(row.close)
        if (
            math.isfinite(close_val)
            and close_val > 0.0
            and (as_of - row.session).days <= _CLOSE_MAX_AGE_DAYS
        ):
            return close_val, row.session

    if stocks is not None:
        start_dt = datetime.combine(as_of - timedelta(days=14), datetime.min.time(), tzinfo=UTC)
        end_dt = datetime.combine(as_of, datetime.max.time(), tzinfo=UTC)
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start_dt,
            end=end_dt,
            adjustment=Adjustment.ALL,
            feed=DataFeed.SIP,
        )
        payload = stocks.get_stock_bars(req)
        bars = payload.get(ticker, []) if isinstance(payload, Mapping) else []
        valid: list[tuple[date, float]] = []
        for bar in bars:
            if not isinstance(bar, Mapping):
                continue
            stamp = str(bar.get("t") or "")[:10]
            bar_date = _parse_date(stamp)
            try:
                bar_close = float(bar["c"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                bar_date is not None
                and bar_date <= as_of
                and math.isfinite(bar_close)
                and bar_close > 0.0
            ):
                valid.append((bar_date, bar_close))
        if valid:
            best_date, best_close = max(valid, key=lambda item: item[0])
            return best_close, best_date

    raise ValueError(f"{ticker}: missing verified positive close on or before {as_of.isoformat()}")


def edgar_market_cap(
    connection: Connection,
    symbol: str,
    companyfacts: Mapping[str, Any],
    *,
    as_of: date,
    stocks: StockHistoricalDataClient | None = None,
) -> tuple[float, float, float, date]:
    """Compute real market capitalization (`shares * verified_close`); fail closed if missing."""
    ticker = symbol.upper()
    shares = edgar_shares_outstanding(companyfacts, as_of=as_of)
    if shares is None or not math.isfinite(shares) or shares <= 0.0:
        raise ValueError(
            f"{ticker}: missing positive SEC EntityCommonStockSharesOutstanding "
            f"on or before {as_of.isoformat()}"
        )
    close, close_session = latest_verified_close(connection, ticker, as_of=as_of, stocks=stocks)
    market_cap = shares * close
    if not math.isfinite(market_cap) or market_cap <= 0.0:
        raise ValueError(f"{ticker}: computed non-positive market capitalization")
    return market_cap, shares, close, close_session


def from_edgar_companyfacts(
    symbol: str,
    companyfacts: Mapping[str, Any],
    *,
    market_cap: float | None = None,
    as_of: date,
    standard: StandardName = "AAOIFI_21",
    activities: frozenset[str] = frozenset(),
) -> FundamentalsSnapshot:
    """Build a point-in-time `FundamentalsSnapshot` from SEC EDGAR XBRL CompanyFacts JSON."""
    us_gaap = (companyfacts.get("facts") or {}).get("us-gaap") or {}
    debt, _ = _extract_edgar_debt(us_gaap, as_of=as_of)
    cash, _ = _extract_edgar_cash(us_gaap, as_of=as_of)
    rec_fact = _latest_xbrl_usd(us_gaap, "AccountsReceivableNetCurrent", as_of=as_of)
    receivables = rec_fact[4] if rec_fact is not None else 0.0
    revenue, impure_income, _ = _extract_edgar_flow_pair(us_gaap, as_of=as_of)
    assets_fact = _latest_xbrl_usd(us_gaap, "Assets", as_of=as_of)
    total_assets = assets_fact[4] if assets_fact is not None else 0.0
    denominator = total_assets if standard == "MSCI_ISLAMIC" else _num(market_cap)
    if denominator <= 0.0:
        raise ValueError(f"{symbol}: missing positive denominator for {standard} screening")

    return FundamentalsSnapshot(
        symbol=symbol.upper(),
        as_of=as_of,
        total_revenue=revenue,
        impure_income=impure_income,
        interest_bearing_debt=debt,
        cash_and_interest_securities=cash,
        accounts_receivable=receivables,
        denominator_value=denominator,
        activities=activities,
    )


def screen_and_record(
    connection: Connection,
    snapshot: FundamentalsSnapshot,
    *,
    standard: StandardName = "AAOIFI_21",
    source: str,
) -> tuple[ShariahVerdict, int]:
    """Evaluate a fundamentals snapshot and persist an immutable bi-temporal verdict row."""
    verdict = standards.evaluate(snapshot, standard)
    row_id = verdicts.record_verdict(connection, verdict, source=source)
    return verdict, row_id
