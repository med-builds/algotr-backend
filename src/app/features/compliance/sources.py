"""Primary-source Shariah screening across equities (SEC EDGAR), certified ETFs, and spot crypto."""

from __future__ import annotations

import csv
import io
import logging
import re
import ssl
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import pandas as pd
import sqlalchemy as sa
import truststore
from alpaca.data.historical import StockHistoricalDataClient
from pydantic import BaseModel
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from app.core.settings import Settings, get_settings
from app.core.tables import compliance, research_data
from app.features.compliance import fundamentals, standards, verdicts
from app.features.compliance.standards import ShariahVerdict, StandardName
from app.features.scanner import lists, screening
from app.features.systematic import earnings_data

logger = logging.getLogger(__name__)

LISTS_DIR = Path("data/scanner/lists")
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_PAUSE = 0.15
REQUEST_TIMEOUT = 30.0
BROWSER_USER_AGENT = "algotr-compliance/1.0"

WAHED_ALLOWED_HOSTS = frozenset({"wahed.com", "www.wahed.com", "cdn.prod.website-files.com"})
SPF_ALLOWED_HOSTS = frozenset({"sp-funds.com", "www.sp-funds.com"})

PROHIBITED_SIC_RANGES: tuple[tuple[int, int, str], ...] = (
    (2082, 2085, "alcohol"),
    (2100, 2199, "tobacco"),
    (3480, 3489, "weapons"),
    (3760, 3769, "weapons"),
    (6000, 6199, "conventional_finance"),
    (6300, 6411, "conventional_insurance"),
)

_SIC_DESCRIPTION_KEYWORDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("alcohol", "brewer", "malt beverage", "distill", "winer", "liquor"), "alcohol"),
    (("tobacco", "cigarette", "cigar"), "tobacco"),
    (("pork", "swine"), "pork"),
    (("gambl", "casino", "wager", "lottery", "betting", "slot machine"), "gambling"),
    (("adult entertainment", "pornograph"), "adult_entertainment"),
    (
        (
            "commercial bank",
            "national commercial",
            "state commercial",
            "savings institution",
            "credit union",
        ),
        "conventional_finance",
    ),
    (("insurance", "surety", "underwrit"), "conventional_insurance"),
    (("ordnance", "ammunition", "guided missile", "firearm", "small arms"), "weapons"),
)


class CertifiedEtfSource(BaseModel, frozen=True):
    symbol: str
    issuer: str
    kind: Literal["spfunds", "wahed"]
    methodology: str
    landing_url: str
    holdings_url: str | None = None
    prospectus_urls: tuple[str, ...] = ()
    allowed_hosts: frozenset[str]
    save_scanner_csv: bool = False


SOURCE_REGISTRY: dict[str, CertifiedEtfSource] = {
    "SPUS": CertifiedEtfSource(
        symbol="SPUS",
        issuer="SP Funds / Tidal ETF Trust",
        kind="spfunds",
        methodology="S&P 500 Shariah Industry Exclusions Index (AAOIFI/S&P Shariah)",
        landing_url="https://www.sp-funds.com/spus/",
        holdings_url="https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPUS.csv",
        prospectus_urls=(
            "https://www.sp-funds.com/wp-content/uploads/2024/05/spfund-497-prospectus-FINAL-1.pdf",
            "https://www.sp-funds.com/wp-content/uploads/spfunds-PRO_2026-11-16.pdf",
        ),
        allowed_hosts=SPF_ALLOWED_HOSTS,
        save_scanner_csv=True,
    ),
    "SPSK": CertifiedEtfSource(
        symbol="SPSK",
        issuer="SP Funds / Tidal ETF Trust",
        kind="spfunds",
        methodology="Dow Jones Sukuk Total Return (ex-Reinvestment) Index",
        landing_url="https://www.sp-funds.com/spsk/",
        holdings_url="https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPSK.csv",
        prospectus_urls=(
            "https://www.sp-funds.com/wp-content/uploads/2024/05/spfund-497-prospectus-FINAL-1.pdf",
            "https://www.sp-funds.com/wp-content/uploads/spfunds-PRO_2026-11-16.pdf",
        ),
        allowed_hosts=SPF_ALLOWED_HOSTS,
        save_scanner_csv=False,
    ),
    "SPWO": CertifiedEtfSource(
        symbol="SPWO",
        issuer="SP Funds / Tidal ETF Trust",
        kind="spfunds",
        methodology="S&P World Ex-US Shariah Screened Index",
        landing_url="https://www.sp-funds.com/spwo/",
        holdings_url="https://www.sp-funds.com/wp-content/uploads/data/TidalFG_Holdings_SPWO.csv",
        prospectus_urls=(
            "https://www.sp-funds.com/wp-content/uploads/2024/05/spfund-497-prospectus-FINAL-1.pdf",
            "https://www.sp-funds.com/wp-content/uploads/spfunds-PRO_2026-11-16.pdf",
        ),
        allowed_hosts=SPF_ALLOWED_HOSTS,
        save_scanner_csv=True,
    ),
    "HLAL": CertifiedEtfSource(
        symbol="HLAL",
        issuer="Wahed Invest LLC",
        kind="wahed",
        methodology="FTSE USA Shariah Index (Wahed Shariah Supervisory Board Fatwa)",
        landing_url="https://www.wahed.com/hlal",
        allowed_hosts=WAHED_ALLOWED_HOSTS,
    ),
    "UMMA": CertifiedEtfSource(
        symbol="UMMA",
        issuer="Wahed Invest LLC",
        kind="wahed",
        methodology="Dow Jones Islamic Market International Titans 100 (Wahed SSB Fatwa)",
        landing_url="https://www.wahed.com/umma",
        allowed_hosts=WAHED_ALLOWED_HOSTS,
    ),
}

CERTIFIED_SHARIAH_ETFS = frozenset(SOURCE_REGISTRY)


@dataclass
class ScreenSummary:
    screened: int = 0
    skipped: dict[str, str] = field(default_factory=dict)
    verdicts: dict[str, ShariahVerdict] = field(default_factory=dict)


def _ssl_context() -> ssl.SSLContext:
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def build_http_client(user_agent: str = BROWSER_USER_AGENT) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
        verify=_ssl_context(),
        transport=httpx.HTTPTransport(retries=2),
    )


def build_sec_client(sec_contact: str) -> httpx.Client:
    contact = sec_contact.strip()
    if not contact:
        raise ValueError("SEC_CONTACT must be configured with a real contact User-Agent")
    return httpx.Client(
        headers={"User-Agent": contact, "Accept-Encoding": "gzip, deflate"},
        timeout=REQUEST_TIMEOUT,
        follow_redirects=True,
        verify=_ssl_context(),
        transport=httpx.HTTPTransport(retries=2),
    )


def activities_from_sic(
    sic: int | str | None, sic_description: str | None = None
) -> frozenset[str]:
    """Map SEC SIC code and description into canonical `PROHIBITED_ACTIVITIES`."""
    found: set[str] = set()
    sic_num: int | None = None
    if sic is not None and str(sic).strip().isdigit():
        sic_num = int(str(sic).strip())
    if sic_num is not None:
        for low, high, activity in PROHIBITED_SIC_RANGES:
            if low <= sic_num <= high:
                found.add(activity)
        if sic_num == 7993:
            found.add("gambling")
    desc = (sic_description or "").strip().lower()
    if desc:
        for keywords, activity in _SIC_DESCRIPTION_KEYWORDS:
            if any(kw in desc for kw in keywords):
                found.add(activity)
    return frozenset(found)


def _validate_url(url: str, allowed_hosts: frozenset[str]) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in allowed_hosts:
        raise ValueError(f"Disallowed URL host or scheme: {url}")
    return url


def _verify_pdf(http: httpx.Client, url: str, allowed_hosts: frozenset[str]) -> str:
    _validate_url(url, allowed_hosts)
    response = http.get(url)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF-"):
        raise ValueError(f"{url}: response is not a valid PDF document")
    return url


def _verify_csv(
    http: httpx.Client, url: str, allowed_hosts: frozenset[str]
) -> tuple[str, list[list[str]]]:
    _validate_url(url, allowed_hosts)
    response = http.get(url)
    response.raise_for_status()
    text = response.text
    head = text.lstrip()[:64].lower()
    if head.startswith("<!doctype") or head.startswith("<html"):
        raise ValueError(f"{url}: expected CSV, received HTML")
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError(f"{url}: CSV has fewer than 2 non-empty rows")
    return text, rows


def _save_dated_csv(name: str, as_of: date, text: str, lists_dir: Path) -> Path:
    snapshot = lists.parse(name, text, as_of)
    previous, _ = lists.newest(lists.Source(name=name), lists_dir)
    if previous and len(snapshot.symbols) < len(previous.symbols) * lists.KEEP_AT_LEAST:
        raise lists.ListFormatError(
            f"{name}: {len(snapshot.symbols)} tickers against {len(previous.symbols)} before"
        )
    lists_dir.mkdir(parents=True, exist_ok=True)
    target = lists_dir / f"{name}-{snapshot.as_of.isoformat()}.csv"
    scratch = target.with_suffix(".csv.tmp")
    scratch.write_text(text)
    scratch.replace(target)
    return target


def _parse_spfunds_holdings_date(text: str, fallback: date) -> tuple[date, int]:
    frame = pd.read_csv(io.StringIO(text), dtype=str)
    cols = {str(col).strip().lower(): col for col in frame.columns}
    date_col = next((cols[k] for k in lists.DATE_COLUMNS if k in cols), None)
    ticker_col = next((cols[k] for k in lists.TICKER_COLUMNS if k in cols), None)
    if ticker_col is None:
        raise ValueError("Holdings CSV missing ticker column")
    non_empty = frame[ticker_col].dropna().astype(str).str.strip()
    count = int((non_empty != "").sum())
    if count == 0:
        raise ValueError("Holdings CSV has zero positions")
    as_of = fallback
    if date_col is not None:
        parsed_dates = pd.to_datetime(frame[date_col], errors="coerce")
        if parsed_dates.notna().any():
            as_of = parsed_dates.max().date()
    return as_of, count


def _resolve_wahed_links(html: str, symbol: str, allowed_hosts: frozenset[str]) -> dict[str, str]:
    raw_urls = re.findall(r'https://[^\s"\'<>]+', html)
    candidates: list[str] = []
    seen: set[str] = set()
    for url in raw_urls:
        if url in seen:
            continue
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "https" and host in allowed_hosts:
            seen.add(url)
            candidates.append(url)

    sym_lower = symbol.lower()
    pdfs = [u for u in candidates if u.lower().endswith(".pdf")]
    csvs = [u for u in candidates if u.lower().endswith(".csv")]

    def pick_pdf(matchers: tuple[str, ...]) -> str | None:
        sym_matches = [
            u for u in pdfs if sym_lower in u.lower() and any(m in u.lower() for m in matchers)
        ]
        if sym_matches:
            return sym_matches[-1]
        any_matches = [u for u in pdfs if any(m in u.lower() for m in matchers)]
        return any_matches[-1] if any_matches else None

    fatwa = pick_pdf(("fatwa", "certificate"))
    prospectus = pick_pdf(("summary%20prospectus", "summary prospectus", "prospectus"))
    soi = pick_pdf(("soi", "schedule%20of%20investments"))
    purification = next(
        (u for u in csvs if "purification" in u.lower() and sym_lower in u.lower()),
        next((u for u in csvs if "purification" in u.lower()), None),
    )

    resolved: dict[str, str] = {}
    if fatwa:
        resolved["fatwa"] = fatwa
    if prospectus:
        resolved["prospectus"] = prospectus
    if soi:
        resolved["soi"] = soi
    if purification:
        resolved["purification"] = purification
    return resolved


def _upsert_compliance(
    connection: Connection,
    symbol: str,
    *,
    allowed: bool,
    reason: str,
    now: datetime,
) -> None:
    stmt = insert(compliance).values(
        symbol=symbol.upper(),
        allowed=allowed,
        reason=reason,
        as_of=now,
    )
    connection.execute(
        stmt.on_conflict_do_update(
            index_elements=[compliance.c.symbol],
            set_={"allowed": allowed, "reason": reason, "as_of": now},
        )
    )


def _record_research(
    connection: Connection,
    *,
    symbol: str,
    dataset: str,
    observation_date: date,
    available_at: datetime,
    source: str,
    source_key: str,
    payload: Mapping[str, Any],
) -> None:
    connection.execute(
        insert(research_data)
        .values(
            symbol=symbol.upper(),
            dataset=dataset,
            observation_date=observation_date,
            available_at=available_at,
            source=source,
            source_key=source_key,
            payload=dict(payload),
        )
        .on_conflict_do_nothing(constraint="research_data_source_key")
    )


def _recent_etf_attestation(
    connection: Connection, symbol: str, *, today: date
) -> Mapping[str, Any] | None:
    cutoff = today - lists.STALE_AFTER
    row = connection.execute(
        sa.select(research_data.c.observation_date, research_data.c.payload)
        .where(
            research_data.c.symbol == symbol.upper(),
            research_data.c.dataset == "etf_shariah_attestation",
            research_data.c.observation_date >= cutoff,
            research_data.c.observation_date <= today,
        )
        .order_by(research_data.c.observation_date.desc(), research_data.c.recorded_at.desc())
        .limit(1)
    ).one_or_none()
    if row is None or not isinstance(row.payload, Mapping):
        return None
    return {"as_of": row.observation_date, "payload": dict(row.payload)}


def screen_crypto(
    connection: Connection,
    symbol: str,
    *,
    coins: Iterable[str],
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
) -> ShariahVerdict:
    """Evaluate a spot cryptocurrency pair via explicit rule-based policy (no fabricated ratios)."""
    today = as_of or datetime.now(UTC).date()
    normalized = symbol.strip().upper()
    if "/" not in normalized:
        raise ValueError(f"{symbol}: expected spot pair format BASE/QUOTE")
    base, quote = normalized.split("/", 1)
    allowlist = {coin.strip().upper() for coin in coins if coin.strip()}
    if quote == "USD" and base in allowlist:
        rationale = (
            f"Spot {normalized}: non-interest spot asset on configured allowlist; "
            f"{screening.CRYPTO_NOTE} (SSB review recommended)"
        )
        verdict = ShariahVerdict(
            symbol=normalized,
            standard=standard,
            as_of=today,
            status="watch",
            allowed=True,
            business_passed=True,
            ratios=[],
            min_headroom=None,
            reasons=[rationale],
        )
    else:
        rationale = f"{base} ({normalized}) is not on the approved spot USD crypto allowlist"
        verdict = ShariahVerdict(
            symbol=normalized,
            standard=standard,
            as_of=today,
            status="breached_freeze_buys",
            allowed=False,
            business_passed=False,
            ratios=[],
            min_headroom=None,
            reasons=[rationale],
        )

    verdicts.record_verdict_if_changed(connection, verdict, source="crypto_rule_policy")
    _upsert_compliance(
        connection,
        normalized,
        allowed=verdict.allowed,
        reason=rationale,
        now=datetime.now(UTC),
    )
    return verdict


def _verify_etf_live(
    spec: CertifiedEtfSource,
    http: httpx.Client,
    *,
    today: date,
    lists_dir: Path,
) -> tuple[date, dict[str, Any], str]:
    if spec.kind == "spfunds":
        assert spec.holdings_url is not None
        csv_text, _rows = _verify_csv(http, spec.holdings_url, spec.allowed_hosts)
        if spec.save_scanner_csv:
            snapshot = lists.parse(spec.symbol, csv_text, today)
            _save_dated_csv(spec.symbol, today, csv_text, lists_dir)
            verified_date = snapshot.as_of
            holdings_count = len(snapshot.symbols)
        else:
            verified_date, holdings_count = _parse_spfunds_holdings_date(csv_text, today)

        verified_prospectus: str | None = None
        last_err: Exception | None = None
        for url in spec.prospectus_urls:
            try:
                verified_prospectus = _verify_pdf(http, url, spec.allowed_hosts)
                break
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
        if verified_prospectus is None:
            raise ValueError(f"{spec.symbol}: prospectus PDF verification failed: {last_err}")

        payload = {
            "issuer": spec.issuer,
            "methodology": spec.methodology,
            "holdings_url": spec.holdings_url,
            "prospectus_url": verified_prospectus,
            "holdings_count": holdings_count,
            "as_of": verified_date.isoformat(),
        }
        rationale = (
            f"Certified Shariah ETF ({spec.issuer}) verified via live holdings CSV "
            f"({holdings_count} positions, as_of={verified_date.isoformat()}) and prospectus PDF "
            f"({verified_prospectus})"
        )
        return verified_date, payload, rationale

    _validate_url(spec.landing_url, spec.allowed_hosts)
    page = http.get(spec.landing_url)
    page.raise_for_status()
    links = _resolve_wahed_links(page.text, spec.symbol, spec.allowed_hosts)
    if "fatwa" not in links:
        raise ValueError(
            f"{spec.symbol}: Fatwa/Shariah certificate link not found on {spec.landing_url}"
        )
    if "prospectus" not in links and "soi" not in links:
        raise ValueError(f"{spec.symbol}: Prospectus/SOI PDF link not found on {spec.landing_url}")

    fatwa_url = _verify_pdf(http, links["fatwa"], spec.allowed_hosts)
    verified_docs = [f"Fatwa={fatwa_url}"]
    prospectus_url: str | None = None
    soi_url: str | None = None
    purification_url: str | None = None
    purification_rows = 0

    if "prospectus" in links:
        prospectus_url = _verify_pdf(http, links["prospectus"], spec.allowed_hosts)
        verified_docs.append(f"Prospectus={prospectus_url}")
    if "soi" in links:
        soi_url = _verify_pdf(http, links["soi"], spec.allowed_hosts)
        verified_docs.append(f"SOI={soi_url}")
    if "purification" in links:
        _, rows = _verify_csv(http, links["purification"], spec.allowed_hosts)
        purification_url = links["purification"]
        purification_rows = len(rows)
        verified_docs.append(f"PurificationCSV={purification_url}")

    payload = {
        "issuer": spec.issuer,
        "methodology": spec.methodology,
        "landing_url": spec.landing_url,
        "fatwa_url": fatwa_url,
        "prospectus_url": prospectus_url,
        "soi_url": soi_url,
        "purification_url": purification_url,
        "purification_rows": purification_rows,
        "as_of": today.isoformat(),
    }
    rationale = (
        f"Certified Shariah ETF ({spec.issuer}) verified on {today.isoformat()} via "
        + ", ".join(verified_docs)
    )
    return today, payload, rationale


def screen_etf(
    connection: Connection,
    symbol: str,
    *,
    http: httpx.Client | None = None,
    lists_dir: Path | None = None,
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
) -> ShariahVerdict:
    """Verify a certified Shariah ETF via primary issuer docs and persist a ratio-free verdict."""
    today = as_of or datetime.now(UTC).date()
    target_dir = lists_dir if lists_dir is not None else LISTS_DIR
    ticker = symbol.strip().upper()
    spec = SOURCE_REGISTRY.get(ticker)
    if spec is None:
        raise ValueError(f"{ticker}: not a registered certified Shariah ETF")

    own_client = http is None
    client = http or build_http_client()
    try:
        verified_date, payload, rationale = _verify_etf_live(
            spec, client, today=today, lists_dir=target_dir
        )
        source_name = "sp_funds" if spec.kind == "spfunds" else "wahed"
        _record_research(
            connection,
            symbol=ticker,
            dataset="etf_shariah_attestation",
            observation_date=verified_date,
            available_at=datetime.now(UTC),
            source=source_name,
            source_key=f"{ticker}:{verified_date.isoformat()}",
            payload={**payload, "rationale": rationale},
        )
    except (httpx.HTTPError, ValueError, lists.ListFormatError) as exc:
        cached = _recent_etf_attestation(connection, ticker, today=today)
        if cached is None:
            raise ValueError(f"{ticker}: primary ETF verification failed ({exc})") from exc
        verified_date = cached["as_of"]
        cached_payload = cached["payload"]
        rationale = str(
            cached_payload.get("rationale")
            or (
                f"Certified Shariah ETF ({spec.issuer}) verified via cached attestation "
                f"({verified_date.isoformat()})"
            )
        )
        logger.warning(
            "Live ETF verification failed for %s (%s); using fresh cached attestation from %s",
            ticker,
            exc,
            verified_date.isoformat(),
        )
    finally:
        if own_client:
            client.close()

    verdict = ShariahVerdict(
        symbol=ticker,
        standard=standard,
        as_of=verified_date,
        status="compliant",
        allowed=True,
        business_passed=True,
        ratios=[],
        min_headroom=None,
        reasons=[rationale],
    )
    verdicts.record_verdict_if_changed(connection, verdict, source="etf_prospectus_holdings")
    _upsert_compliance(
        connection,
        ticker,
        allowed=True,
        reason=rationale,
        now=datetime.now(UTC),
    )
    return verdict


def fetch_sec_cik_map(
    sec_http: httpx.Client,
    *,
    pause: float = SEC_PAUSE,
) -> dict[str, int]:
    response = sec_http.get(SEC_TICKERS_URL)
    response.raise_for_status()
    raw: Any = response.json()
    if not isinstance(raw, Mapping):
        raise ValueError("SEC company_tickers.json returned unexpected structure")
    mapping: dict[str, int] = {}
    for entry in raw.values():
        if not isinstance(entry, Mapping):
            continue
        ticker = str(entry.get("ticker") or "").strip().upper()
        cik_raw = entry.get("cik_str")
        if not ticker or cik_raw is None:
            continue
        cik = int(cik_raw)
        mapping[ticker] = cik
        mapping[ticker.replace("-", ".")] = cik
    if pause > 0:
        time.sleep(pause)
    return mapping


def _persist_eodhd_earnings(
    connection: Connection, symbol: str, payload: Mapping[str, Any]
) -> None:
    for event in earnings_data.parse_history(symbol, payload):
        connection.execute(
            insert(research_data)
            .values(
                symbol=event.symbol,
                dataset="earnings_surprise",
                observation_date=event.report_date,
                available_at=event.available_at,
                source=event.source,
                source_key=f"{event.fiscal_period.isoformat()}:{event.report_date.isoformat()}",
                payload=event.model_dump(mode="json"),
            )
            .on_conflict_do_nothing(constraint="research_data_source_key")
        )


def _audited_equity_verdict(
    verdict: ShariahVerdict,
    *,
    audit_note: str,
) -> ShariahVerdict:
    reasons = [*verdict.reasons, audit_note] if verdict.reasons else [audit_note]
    return verdict.model_copy(update={"reasons": reasons})


def screen_equity(
    connection: Connection,
    symbol: str,
    *,
    sec_contact: str | None = None,
    eodhd_api_key: str | None = None,
    eodhd_fetcher: Callable[[str], Mapping[str, Any]] | None = None,
    sec_http: httpx.Client | None = None,
    cik_map: Mapping[str, int] | None = None,
    stocks: StockHistoricalDataClient | None = None,
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
    pause: float = SEC_PAUSE,
) -> ShariahVerdict:
    """Screen an equity via EODHD (when valid 200) or SEC EDGAR XBRL + SIC primary source."""
    today = as_of or datetime.now(UTC).date()
    ticker = symbol.strip().upper()

    if eodhd_fetcher is not None or (eodhd_api_key and eodhd_api_key.strip()):
        try:
            if eodhd_fetcher is not None:
                payload = eodhd_fetcher(ticker)
            else:
                url = f"https://eodhd.com/api/fundamentals/{ticker}.US"
                with build_http_client() as http:
                    resp = http.get(url, params={"api_token": eodhd_api_key, "fmt": "json"})
                    resp.raise_for_status()
                    raw: Any = resp.json()
                    payload = raw if isinstance(raw, Mapping) else {}
            _persist_eodhd_earnings(connection, ticker, payload)
            snapshot = fundamentals.from_eodhd(ticker, payload, as_of=today, standard=standard)
            verdict = standards.evaluate(snapshot, standard)
            rationale = "; ".join(verdict.reasons) if verdict.reasons else f"Passed {standard}"
            verdicts.record_verdict_if_changed(connection, verdict, source="eodhd")
            _upsert_compliance(
                connection,
                ticker,
                allowed=verdict.allowed,
                reason=rationale,
                now=datetime.now(UTC),
            )
            return verdict
        except (httpx.HTTPError, ValueError) as exc:
            logger.info(
                "EODHD fundamentals unavailable for %s (%s); routing to SEC EDGAR primary source",
                ticker,
                exc,
            )

    contact = (sec_contact or "").strip()
    if not contact and sec_http is None:
        raise ValueError(f"{ticker}: SEC EDGAR screening skipped because SEC_CONTACT is unset")

    own_sec = sec_http is None
    client = sec_http or build_sec_client(contact)
    try:
        ciks = cik_map if cik_map is not None else fetch_sec_cik_map(client, pause=pause)
        cik = ciks.get(ticker) or ciks.get(ticker.replace(".", "-"))
        if cik is None:
            raise ValueError(f"{ticker}: ticker not found in SEC company_tickers.json")

        sub_resp = client.get(SEC_SUBMISSIONS_URL.format(cik=cik))
        sub_resp.raise_for_status()
        submissions: Any = sub_resp.json()
        if not isinstance(submissions, Mapping):
            raise ValueError(f"{ticker}: invalid SEC submissions payload")
        if pause > 0:
            time.sleep(pause)

        facts_resp = client.get(SEC_COMPANYFACTS_URL.format(cik=cik))
        facts_resp.raise_for_status()
        companyfacts: Any = facts_resp.json()
        if not isinstance(companyfacts, Mapping):
            raise ValueError(f"{ticker}: invalid SEC companyfacts payload")
        if pause > 0:
            time.sleep(pause)
    finally:
        if own_sec:
            client.close()

    sic = submissions.get("sic")
    sic_desc = str(submissions.get("sicDescription") or "").strip()
    activities = activities_from_sic(sic, sic_desc)

    shares: float | None = None
    close: float | None = None
    close_session: date | None = None
    market_cap: float | None = None
    if standard != "MSCI_ISLAMIC":
        market_cap, shares, close, close_session = fundamentals.edgar_market_cap(
            connection, ticker, companyfacts, as_of=today, stocks=stocks
        )

    snapshot = fundamentals.from_edgar_companyfacts(
        ticker,
        companyfacts,
        market_cap=market_cap,
        as_of=today,
        standard=standard,
        activities=activities,
    )
    latest_filing = fundamentals.edgar_latest_filing_date(companyfacts, as_of=today)
    base_verdict = standards.evaluate(snapshot, standard)

    ratio_summary = ", ".join(f"{r.name}={r.value:.2%}" for r in base_verdict.ratios)
    filing_str = latest_filing.isoformat() if latest_filing else today.isoformat()
    audit_note = (
        f"SEC EDGAR CIK {cik:010d} (SIC {sic or 'n/a'} {sic_desc or ''}, "
        f"filed <= {filing_str}): {ratio_summary}"
    ).strip()
    audited_verdict = _audited_equity_verdict(base_verdict, audit_note=audit_note)

    available_at = datetime.combine(
        max(today, latest_filing or today), datetime.max.time(), tzinfo=UTC
    )
    _record_research(
        connection,
        symbol=ticker,
        dataset="shariah_sec_snapshot",
        observation_date=today,
        available_at=available_at,
        source="sec_edgar",
        source_key=f"{cik:010d}:{filing_str}:{today.isoformat()}",
        payload={
            "cik": f"{cik:010d}",
            "sic": str(sic) if sic is not None else None,
            "sic_description": sic_desc,
            "activities": sorted(activities),
            "latest_filing_date": filing_str,
            "shares_outstanding": shares,
            "verified_close": close,
            "close_session": close_session.isoformat() if close_session else None,
            "market_cap": market_cap,
            "snapshot": snapshot.model_dump(mode="json"),
        },
    )
    verdicts.record_verdict_if_changed(connection, audited_verdict, source="sec_edgar_xbrl")
    rationale = "; ".join(audited_verdict.reasons)
    _upsert_compliance(
        connection,
        ticker,
        allowed=audited_verdict.allowed,
        reason=rationale,
        now=datetime.now(UTC),
    )
    return audited_verdict


def screen_universe(
    connection: Connection,
    symbols: Iterable[str],
    *,
    settings: Settings | None = None,
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
    http: httpx.Client | None = None,
    sec_http: httpx.Client | None = None,
    eodhd_fetcher: Callable[[str], Mapping[str, Any]] | None = None,
    stocks: StockHistoricalDataClient | None = None,
    lists_dir: Path | None = None,
    pause: float | None = None,
) -> ScreenSummary:
    """Screen a mixed universe (equities, certified ETFs, spot crypto) via primary sources."""
    cfg = settings or get_settings()
    today = as_of or datetime.now(UTC).date()
    effective_pause = SEC_PAUSE if pause is None else pause
    normalized = sorted({sym.strip().upper() for sym in symbols if sym and sym.strip()})
    summary = ScreenSummary()

    own_http = http is None
    shared_http = http or build_http_client()
    own_sec = False
    shared_sec = sec_http
    cik_map: dict[str, int] | None = None
    sec_contact = (cfg.sec_contact or "").strip()

    try:
        for symbol in normalized:
            try:
                if "/" in symbol:
                    verdict = screen_crypto(
                        connection,
                        symbol,
                        coins=cfg.crypto_coins,
                        standard=standard,
                        as_of=today,
                    )
                elif symbol in CERTIFIED_SHARIAH_ETFS:
                    verdict = screen_etf(
                        connection,
                        symbol,
                        http=shared_http,
                        lists_dir=lists_dir,
                        standard=standard,
                        as_of=today,
                    )
                else:
                    if shared_sec is None and sec_contact and eodhd_fetcher is None:
                        shared_sec = build_sec_client(sec_contact)
                        own_sec = True
                    if shared_sec is not None and cik_map is None:
                        try:
                            cik_map = fetch_sec_cik_map(shared_sec, pause=effective_pause)
                        except (httpx.HTTPError, ValueError) as exc:
                            logger.warning("SEC ticker map fetch failed: %s", exc)
                            cik_map = {}
                    verdict = screen_equity(
                        connection,
                        symbol,
                        sec_contact=sec_contact,
                        eodhd_api_key=cfg.eodhd_api_key,
                        eodhd_fetcher=eodhd_fetcher,
                        sec_http=shared_sec,
                        cik_map=cik_map,
                        stocks=stocks,
                        standard=standard,
                        as_of=today,
                        pause=effective_pause,
                    )
                summary.verdicts[symbol] = verdict
                summary.screened += 1
            except (httpx.HTTPError, ValueError, lists.ListFormatError) as exc:
                logger.warning("Shariah screening skipped for %s: %s", symbol, exc)
                summary.skipped[symbol] = str(exc)
    finally:
        if own_http:
            shared_http.close()
        if own_sec and shared_sec is not None:
            shared_sec.close()

    return summary
