from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import sqlalchemy as sa

from app.core.settings import Settings
from app.core.tables import compliance, compliance_verdicts, daily_bars, research_data
from app.features.compliance import sources, verdicts
from app.features.compliance.standards import ShariahVerdict


def _sec_companyfacts(
    *,
    shares: float = 10_000_000.0,
    debt_lt_curr: float = 100_000_000.0,
    debt_lt_noncurr: float = 200_000_000.0,
    cash: float = 150_000_000.0,
    mkt_sec: float = 50_000_000.0,
    revenue: float = 2_000_000_000.0,
    impure: float = 10_000_000.0,
) -> dict[str, Any]:
    return {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [{"end": "2026-09-26", "filed": "2026-11-03", "val": shares}]
                    }
                }
            },
            "us-gaap": {
                "LongTermDebtCurrent": {
                    "units": {
                        "USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": debt_lt_curr}]
                    }
                },
                "LongTermDebtNoncurrent": {
                    "units": {
                        "USD": [
                            {"end": "2026-09-26", "filed": "2026-11-03", "val": debt_lt_noncurr}
                        ]
                    }
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": cash}]}
                },
                "MarketableSecuritiesCurrent": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": mkt_sec}]}
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-09-28",
                                "end": "2026-09-26",
                                "filed": "2026-11-03",
                                "val": revenue,
                            }
                        ]
                    }
                },
                "InvestmentIncomeInterest": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-09-28",
                                "end": "2026-09-26",
                                "filed": "2026-11-03",
                                "val": impure,
                            }
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2026-09-26", "filed": "2026-11-03", "val": 1_500_000_000.0}
                        ]
                    }
                },
            },
        }
    }


def test_sec_equity_screening_and_eodhd_403_fallback(database: sa.engine.Engine) -> None:
    def sec_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "QuantAlgo Test contact@example.com"
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(
                200,
                json={
                    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                    "1": {"cik_str": 19617, "ticker": "JPM", "title": "JPMorgan Chase & Co"},
                },
            )
        if "CIK0000320193" in url and "submissions" in url:
            return httpx.Response(
                200, json={"sic": "3571", "sicDescription": "Electronic Computers"}
            )
        if "CIK0000320193" in url and "companyfacts" in url:
            return httpx.Response(200, json=_sec_companyfacts())
        if "CIK0000019617" in url and "submissions" in url:
            return httpx.Response(
                200, json={"sic": "6021", "sicDescription": "National Commercial Banks"}
            )
        if "CIK0000019617" in url and "companyfacts" in url:
            return httpx.Response(
                200, json=_sec_companyfacts(debt_lt_curr=10.0, debt_lt_noncurr=10.0)
            )
        return httpx.Response(404)

    def failing_eodhd(symbol: str) -> dict[str, Any]:
        req = httpx.Request("GET", f"https://eodhd.com/api/fundamentals/{symbol}.US")
        resp = httpx.Response(403, request=req, text="Only EOD data allowed for free users")
        raise httpx.HTTPStatusError("403 Forbidden", request=req, response=resp)

    with database.begin() as conn:
        for sym, close in (("AAPL", 250.0), ("JPM", 200.0)):
            conn.execute(
                sa.insert(daily_bars).values(
                    symbol=sym,
                    session=date(2026, 12, 28),
                    open=close,
                    close=close,
                    source="alpaca",
                    quality_flags=0,
                )
            )
        with httpx.Client(
            transport=httpx.MockTransport(sec_handler),
            headers={"User-Agent": "QuantAlgo Test contact@example.com"},
        ) as sec_http:
            aapl = sources.screen_equity(
                conn,
                "AAPL",
                sec_contact="QuantAlgo Test contact@example.com",
                eodhd_fetcher=failing_eodhd,
                sec_http=sec_http,
                as_of=date(2026, 12, 29),
                pause=0.0,
            )
            jpm = sources.screen_equity(
                conn,
                "JPM",
                sec_contact="QuantAlgo Test contact@example.com",
                eodhd_fetcher=failing_eodhd,
                sec_http=sec_http,
                as_of=date(2026, 12, 29),
                pause=0.0,
            )

        assert aapl.allowed is True
        assert aapl.status == "compliant"
        assert jpm.allowed is False
        assert jpm.business_passed is False
        assert jpm.status == "breached_freeze_buys"

        verdict_rows = conn.execute(
            sa.select(compliance_verdicts).order_by(compliance_verdicts.c.symbol)
        ).all()
        assert len(verdict_rows) == 2
        assert verdict_rows[0].symbol == "AAPL"
        assert verdict_rows[0].source == "sec_edgar_xbrl"
        assert "CIK 0000320193" in verdict_rows[0].rationale
        assert verdict_rows[1].symbol == "JPM"
        assert verdict_rows[1].allowed is False

        snap_rows = conn.execute(
            sa.select(research_data).where(research_data.c.dataset == "shariah_sec_snapshot")
        ).all()
        assert {row.symbol for row in snap_rows} == {"AAPL", "JPM"}


def test_sec_equity_fails_closed_when_sec_contact_empty(database: sa.engine.Engine) -> None:
    with database.begin() as conn:
        with pytest.raises(ValueError, match="SEC_CONTACT is unset"):
            sources.screen_equity(conn, "AAPL", sec_contact="", as_of=date(2026, 12, 29))
        count = conn.execute(
            sa.select(sa.func.count()).select_from(compliance_verdicts)
        ).scalar_one()
        assert count == 0


def test_certified_shariah_etfs_verify_live_docs_and_never_fabricate_ratios(
    database: sa.engine.Engine, tmp_path: Path
) -> None:
    spus_csv = (
        "Date,Account,StockTicker,CUSIP,SecurityName,Shares,Price,MarketValue,Weightings\n"
        "12/29/2026,SPUS,AAPL,037833100,Apple Inc,100,250,25000,10.0%\n"
        "12/29/2026,SPUS,MSFT,594918104,Microsoft Corp,50,400,20000,8.0%\n"
    )
    hlal_html = (
        "<html><body>"
        '<a href="https://evil.example.com/fake-fatwa.pdf">Ignore</a>'
        '<a href="https://cdn.prod.website-files.com/abc/'
        '6a4b59af_Shariah%20Certificate%20(Fatwa)%20-%20HLAL.pdf">Fatwa</a>'
        '<a href="https://cdn.prod.website-files.com/abc/'
        '6ad08126_HLAL%20Summary%20Prospectus.pdf">Summary Prospectus</a>'
        '<a href="https://cdn.prod.website-files.com/abc/'
        '6ad973d3_Wahed%20FTSE%20USA%20Shariah%20ETF%20-%20SOI%20(8.31.2026).pdf">SOI</a>'
        '<a href="https://cdn.prod.website-files.com/abc/'
        '6b111d3b_HLAL_PurificationQ3-2026.csv">Purification</a>'
        "</body></html>"
    )
    hlal_csv = ",2026 HLAL Dividends\nDVD per share,0.077\nPurification,0.00385\n"

    def etf_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "evil.example.com" not in url
        if url.endswith("TidalFG_Holdings_SPUS.csv"):
            return httpx.Response(200, text=spus_csv)
        if url.endswith(".pdf"):
            return httpx.Response(200, content=b"%PDF-1.6\n%mock")
        if url == "https://www.wahed.com/hlal":
            return httpx.Response(200, text=hlal_html)
        if url.endswith("HLAL_PurificationQ3-2026.csv"):
            return httpx.Response(200, text=hlal_csv)
        return httpx.Response(404)

    with (
        database.begin() as conn,
        httpx.Client(transport=httpx.MockTransport(etf_handler)) as http,
    ):
        spus = sources.screen_etf(
            conn, "SPUS", http=http, lists_dir=tmp_path, as_of=date(2026, 12, 29)
        )
        hlal = sources.screen_etf(
            conn, "HLAL", http=http, lists_dir=tmp_path, as_of=date(2026, 12, 29)
        )

        assert spus.allowed is True and spus.ratios == [] and spus.min_headroom is None
        assert hlal.allowed is True and hlal.ratios == [] and hlal.min_headroom is None
        assert (tmp_path / "SPUS-2026-12-29.csv").exists()

        rows = conn.execute(
            sa.select(compliance_verdicts).order_by(compliance_verdicts.c.symbol)
        ).all()
        assert len(rows) == 2
        for row in rows:
            assert row.debt_ratio is None
            assert row.cash_ratio is None
            assert row.receivables_ratio is None
            assert row.impure_income_ratio is None
            assert row.min_headroom is None
            assert row.source == "etf_prospectus_holdings"


def test_certified_etf_fails_closed_when_unreachable_or_invalid(
    database: sa.engine.Engine, tmp_path: Path
) -> None:
    def broken_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("TidalFG_Holdings_SPUS.csv"):
            return httpx.Response(200, text="Date,StockTicker\n12/29/2026,AAPL\n")
        if str(request.url).endswith(".pdf"):
            return httpx.Response(200, content=b"<html>not a pdf</html>")
        return httpx.Response(503)

    with (
        database.begin() as conn,
        httpx.Client(transport=httpx.MockTransport(broken_handler)) as http,
    ):
        with pytest.raises(ValueError, match="primary ETF verification failed"):
            sources.screen_etf(
                conn, "SPUS", http=http, lists_dir=tmp_path, as_of=date(2026, 12, 29)
            )
        with pytest.raises(ValueError, match="primary ETF verification failed"):
            sources.screen_etf(
                conn, "HLAL", http=http, lists_dir=tmp_path, as_of=date(2026, 12, 29)
            )
        assert (
            conn.execute(sa.select(sa.func.count()).select_from(compliance_verdicts)).scalar_one()
            == 0
        )


def test_spot_crypto_and_verdict_idempotency(database: sa.engine.Engine, tmp_path: Path) -> None:
    settings = Settings(
        alpaca_api_key="key",
        alpaca_api_secret="secret",
        sec_contact="QuantAlgo Test contact@example.com",
        crypto_coins=["BTC", "ETH"],
    )

    def etf_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("TidalFG_Holdings_SPUS.csv"):
            return httpx.Response(200, text="Date,StockTicker\n12/29/2026,AAPL\n12/29/2026,MSFT\n")
        if url.endswith(".pdf"):
            return httpx.Response(200, content=b"%PDF-1.6\n")
        return httpx.Response(404)

    with (
        database.begin() as conn,
        httpx.Client(transport=httpx.MockTransport(etf_handler)) as http,
    ):
        first = sources.screen_universe(
            conn,
            ["BTC/USD", "DOGE/USD", "SPUS"],
            settings=settings,
            as_of=date(2026, 12, 29),
            http=http,
            lists_dir=tmp_path,
            pause=0.0,
        )
        second = sources.screen_universe(
            conn,
            ["BTC/USD", "DOGE/USD", "SPUS"],
            settings=settings,
            as_of=date(2026, 12, 29),
            http=http,
            lists_dir=tmp_path,
            pause=0.0,
        )
        assert first.screened == 3
        assert second.screened == 3

        # Idempotent: only 3 rows (not 6) written when nothing changed.
        rows = conn.execute(
            sa.select(compliance_verdicts).order_by(compliance_verdicts.c.symbol)
        ).all()
        assert len(rows) == 3
        by_sym = {row.symbol: row for row in rows}
        assert by_sym["BTC/USD"].status == "watch"
        assert by_sym["BTC/USD"].allowed is True
        assert by_sym["BTC/USD"].source == "crypto_rule_policy"
        assert by_sym["BTC/USD"].debt_ratio is None
        assert "scholarly opinion" in by_sym["BTC/USD"].rationale.lower()

        assert by_sym["DOGE/USD"].status == "breached_freeze_buys"
        assert by_sym["DOGE/USD"].allowed is False
        assert by_sym["DOGE/USD"].source == "crypto_rule_policy"

        # Verify record_verdict_if_changed inserts a new row when as_of changes.
        next_day = ShariahVerdict(
            symbol="BTC/USD",
            standard="AAOIFI_21",
            as_of=date(2026, 12, 30),
            status="watch",
            allowed=True,
            business_passed=True,
            ratios=[],
            min_headroom=None,
            reasons=[by_sym["BTC/USD"].rationale],
        )
        new_id = verdicts.record_verdict_if_changed(conn, next_day, source="crypto_rule_policy")
        assert new_id != by_sym["BTC/USD"].id
        assert conn.execute(sa.select(sa.func.count()).select_from(compliance)).scalar_one() == 3
