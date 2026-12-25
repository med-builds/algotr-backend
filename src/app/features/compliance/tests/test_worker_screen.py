from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
import sqlalchemy as sa

from app import worker
from app.core.settings import Settings
from app.core.tables import compliance, compliance_verdicts, daily_bars, node_positions
from app.features.compliance import sources
from app.features.portfolio import service as portfolio_service
from app.features.systematic.catalog import STRATEGIES


def _eodhd_payload(debt: float = 100.0, sector: str = "Technology") -> dict[str, object]:
    return {
        "General": {"Sector": sector, "Industry": "Software"},
        "Highlights": {"MarketCapitalization": 1000.0, "RevenueTTM": 500.0},
        "Financials": {
            "Balance_Sheet": {
                "quarterly": {
                    "2026-06-30": {
                        "shortLongTermDebtTotal": debt,
                        "cashAndShortTermInvestments": 50.0,
                        "netReceivables": 30.0,
                        "totalAssets": 800.0,
                    }
                }
            },
            "Income_Statement": {
                "quarterly": {"2026-06-30": {"totalRevenue": 500.0, "interestIncome": 5.0}}
            },
        },
    }


def test_screen_symbols_from_eodhd_writes_bitemporal_and_current_tables(
    database: sa.engine.Engine,
) -> None:
    payloads = {
        "MSFT": _eodhd_payload(debt=100.0, sector="Technology"),
        "JPM": _eodhd_payload(debt=100.0, sector="Financial Services"),
    }

    def fetch(symbol: str) -> dict[str, object]:
        if symbol == "BAD":
            raise ValueError("missing data")
        return payloads[symbol]

    with database.begin() as connection:
        count = worker.screen_symbols_from_eodhd(
            connection,
            ["MSFT", "JPM", "BTC/USD", "BAD"],
            fetch,
            as_of=date(2026, 6, 30),
        )
    assert count == 2

    with database.connect() as connection:
        current = {
            row.symbol: row.allowed
            for row in connection.execute(sa.select(compliance.c.symbol, compliance.c.allowed))
        }
        verdict_rows = connection.execute(
            sa.select(compliance_verdicts.c.symbol, compliance_verdicts.c.allowed)
        ).all()

    assert current == {"MSFT": True, "JPM": False}
    assert sorted((row.symbol, row.allowed) for row in verdict_rows) == [
        ("JPM", False),
        ("MSFT", True),
    ]


def test_shariah_universe_collects_stream_strategies_compliance_and_holdings(
    database: sa.engine.Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        alpaca_api_key="key",
        alpaca_api_secret="secret",
        stream_symbols=["AAPL", "BTC/USD"],
    )
    fake_positions = [SimpleNamespace(symbol="BTCUSD", asset_class="crypto")]
    monkeypatch.setattr(portfolio_service, "list_positions", lambda _client: fake_positions)
    monkeypatch.setattr(worker, "get_trading_client", lambda: MagicMock())

    with database.begin() as connection:
        connection.execute(sa.insert(compliance).values(symbol="NVDA", allowed=True, reason="test"))
        connection.execute(
            sa.insert(node_positions).values(
                instrument_id="SPUS.ALPACA",
                side="long",
                quantity=Decimal("10"),
                updated=datetime.now(UTC),
            )
        )
        universe = worker.shariah_universe(connection, settings)

    assert {"AAPL", "BTC/USD", "HLAL", "NVDA", "SPUS"}.issubset(universe)


def test_nightly_shariah_screen_runs_without_eodhd_key(
    database: sa.engine.Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(
        alpaca_api_key="key",
        alpaca_api_secret="secret",
        eodhd_api_key=None,
        sec_contact="QuantAlgo Test contact@example.com",
        stream_symbols=["AAPL", "BTC/USD"],
        crypto_coins=["BTC"],
    )
    with database.begin() as connection:
        connection.execute(
            sa.insert(daily_bars).values(
                symbol="AAPL",
                session=date(2026, 12, 28),
                open=250.0,
                close=250.0,
                source="alpaca",
                quality_flags=0,
            )
        )

    def etf_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("TidalFG_Holdings_SPUS.csv"):
            return httpx.Response(200, text="Date,StockTicker\n12/29/2026,AAPL\n")
        if url.endswith(".pdf"):
            return httpx.Response(200, content=b"%PDF-1.6\n")
        if url == "https://www.wahed.com/hlal":
            return httpx.Response(
                200,
                text=(
                    '<a href="https://cdn.prod.website-files.com/1/Fatwa-HLAL.pdf">F</a>'
                    '<a href="https://cdn.prod.website-files.com/1/HLAL-Prospectus.pdf">P</a>'
                ),
            )
        return httpx.Response(404)

    def sec_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 320193, "ticker": "AAPL"}})
        if "submissions" in url:
            return httpx.Response(
                200, json={"sic": "3571", "sicDescription": "Electronic Computers"}
            )
        if "companyfacts" in url:
            return httpx.Response(
                200,
                json={
                    "facts": {
                        "dei": {
                            "EntityCommonStockSharesOutstanding": {
                                "units": {
                                    "shares": [
                                        {
                                            "end": "2026-09-26",
                                            "filed": "2026-11-03",
                                            "val": 10_000_000,
                                        }
                                    ]
                                }
                            }
                        },
                        "us-gaap": {
                            "LongTermDebt": {
                                "units": {
                                    "USD": [
                                        {
                                            "end": "2026-09-26",
                                            "filed": "2026-11-03",
                                            "val": 100_000_000,
                                        }
                                    ]
                                }
                            },
                            "RevenueFromContractWithCustomerExcludingAssessedTax": {
                                "units": {
                                    "USD": [
                                        {
                                            "start": "2025-09-28",
                                            "end": "2026-09-26",
                                            "filed": "2026-11-03",
                                            "val": 1_000_000_000,
                                        }
                                    ]
                                }
                            },
                        },
                    }
                },
            )
        return httpx.Response(404)

    @contextmanager
    def test_tx() -> Iterator[sa.engine.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(worker, "transaction", test_tx)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(STRATEGIES, "refresh", lambda: True)
    monkeypatch.setattr(
        worker, "shariah_universe", lambda _c, _s: {"AAPL", "BTC/USD", "SPUS", "HLAL"}
    )
    monkeypatch.setattr(worker, "get_stock_data_client", lambda: None)
    monkeypatch.setattr(sources, "LISTS_DIR", tmp_path)
    monkeypatch.setattr(sources, "SEC_PAUSE", 0.0)
    monkeypatch.setattr(
        sources,
        "build_http_client",
        lambda: httpx.Client(transport=httpx.MockTransport(etf_handler)),
    )
    monkeypatch.setattr(
        sources,
        "build_sec_client",
        lambda _ua: httpx.Client(transport=httpx.MockTransport(sec_handler)),
    )

    count = worker.nightly_shariah_screen()
    assert count == 4

    with database.connect() as connection:
        verdicts_by_sym = {
            row.symbol: (row.allowed, row.status, row.source)
            for row in connection.execute(
                sa.select(
                    compliance_verdicts.c.symbol,
                    compliance_verdicts.c.allowed,
                    compliance_verdicts.c.status,
                    compliance_verdicts.c.source,
                )
            )
        }
    assert verdicts_by_sym == {
        "AAPL": (True, "compliant", "sec_edgar_xbrl"),
        "BTC/USD": (True, "watch", "crypto_rule_policy"),
        "HLAL": (True, "compliant", "etf_prospectus_holdings"),
        "SPUS": (True, "compliant", "etf_prospectus_holdings"),
    }
