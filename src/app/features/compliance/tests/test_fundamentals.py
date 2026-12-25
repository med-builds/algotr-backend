from datetime import date
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa

from app.core.tables import daily_bars
from app.features.compliance import fundamentals, standards


def test_from_eodhd_extracts_ratios_and_prohibited_sectors() -> None:
    payload = {
        "General": {"Sector": "Technology", "Industry": "Consumer Electronics"},
        "Highlights": {"MarketCapitalization": 1000.0, "RevenueTTM": 500.0},
        "Financials": {
            "Balance_Sheet": {
                "quarterly": {
                    "2026-06-30": {
                        "shortLongTermDebtTotal": 150.0,
                        "cashAndShortTermInvestments": 100.0,
                        "netReceivables": 40.0,
                        "totalAssets": 800.0,
                    }
                }
            },
            "Income_Statement": {
                "quarterly": {"2026-06-30": {"totalRevenue": 500.0, "interestIncome": 5.0}}
            },
        },
    }
    snap = fundamentals.from_eodhd("AAPL", payload, as_of=date(2026, 6, 30))
    verdict = standards.evaluate(snap, "AAOIFI_21")
    assert verdict.allowed is True
    assert verdict.status == "compliant"

    bank_payload = {
        **payload,
        "General": {"Sector": "Financial Services", "Industry": "Banks"},
    }
    bank_snap = fundamentals.from_eodhd("JPM", bank_payload, as_of=date(2026, 6, 30))
    bank_verdict = standards.evaluate(bank_snap, "AAOIFI_21")
    assert bank_verdict.allowed is False
    assert bank_verdict.business_passed is False


def test_from_eodhd_refuses_missing_denominator() -> None:
    with pytest.raises(ValueError, match="missing positive denominator"):
        fundamentals.from_eodhd("BAD", {}, as_of=date(2026, 6, 30))


def test_from_edgar_companyfacts_respects_as_of_cutoff() -> None:
    companyfacts = {
        "facts": {
            "us-gaap": {
                "LongTermDebt": {
                    "units": {
                        "USD": [
                            {"end": "2025-12-31", "filed": "2026-02-01", "val": 100.0},
                            {"end": "2025-12-31", "filed": "2026-07-01", "val": 700.0},
                            {"end": "2026-09-30", "filed": "2026-10-30", "val": 900.0},
                        ]
                    }
                },
                "Revenues": {
                    "units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "val": 1000.0}]}
                },
                "Assets": {
                    "units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "val": 1000.0}]}
                },
            }
        }
    }
    snap = fundamentals.from_edgar_companyfacts(
        "MSFT",
        companyfacts,
        market_cap=1000.0,
        as_of=date(2026, 6, 30),
    )
    assert snap.interest_bearing_debt == 100.0
    assert standards.evaluate(snap, "AAOIFI_21").allowed is True


def test_from_edgar_companyfacts_combines_debt_cash_and_aligns_flow_durations() -> None:
    companyfacts = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"end": "2026-09-26", "filed": "2026-11-03", "val": 100.0},
                            {"end": "2026-12-20", "filed": "2027-01-15", "val": 200.0},
                        ]
                    }
                }
            },
            "us-gaap": {
                # Stale 2015 combined debt should NOT override newer 2026 component debt.
                "DebtLongtermAndShorttermCombinedAmount": {
                    "units": {"USD": [{"end": "2015-03-31", "filed": "2015-04-20", "val": 9999.0}]}
                },
                "LongTermDebtCurrent": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 10.0}]}
                },
                "CommercialPaper": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 5.0}]}
                },
                "LongTermDebtNoncurrent": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 70.0}]}
                },
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 30.0}]}
                },
                "MarketableSecuritiesCurrent": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 20.0}]}
                },
                "MarketableSecuritiesNoncurrent": {
                    "units": {"USD": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 40.0}]}
                },
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2026-03-29",
                                "end": "2026-06-27",
                                "filed": "2026-07-31",
                                "val": 100.0,
                            },
                            {
                                "start": "2025-09-28",
                                "end": "2026-09-26",
                                "filed": "2026-11-03",
                                "val": 500.0,
                            },
                        ]
                    }
                },
                "InvestmentIncomeInterest": {
                    "units": {
                        "USD": [
                            # 3m row for Q3 + 12m row for FY: must pick 12m to match revenue.
                            {
                                "start": "2026-03-29",
                                "end": "2026-06-27",
                                "filed": "2026-07-31",
                                "val": 2.0,
                            },
                            {
                                "start": "2025-09-28",
                                "end": "2026-09-26",
                                "filed": "2026-11-03",
                                "val": 10.0,
                            },
                        ]
                    }
                },
            },
        }
    }
    snap = fundamentals.from_edgar_companyfacts(
        "AAPL",
        companyfacts,
        market_cap=1000.0,
        as_of=date(2026, 12, 29),
    )
    assert snap.interest_bearing_debt == 85.0
    assert snap.cash_and_interest_securities == 90.0
    assert snap.total_revenue == 500.0
    assert snap.impure_income == 10.0
    assert fundamentals.edgar_shares_outstanding(companyfacts, as_of=date(2026, 12, 29)) == 100.0


def test_from_edgar_avoids_3m_vs_12m_flow_mismatch() -> None:
    companyfacts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "filed": "2026-02-01",
                                "val": 1000.0,
                            }
                        ]
                    }
                },
                "InvestmentIncomeInterest": {
                    "units": {
                        "USD": [
                            # Only a 3m quarterly row exists -> must NOT mix with 12m revenue.
                            {
                                "start": "2025-10-01",
                                "end": "2025-12-31",
                                "filed": "2026-02-01",
                                "val": 40.0,
                            }
                        ]
                    }
                },
            }
        }
    }
    snap = fundamentals.from_edgar_companyfacts(
        "TEST", companyfacts, market_cap=2000.0, as_of=date(2026, 6, 30)
    )
    assert snap.total_revenue == 1000.0
    assert snap.impure_income == 0.0


def test_edgar_market_cap_uses_verified_close_and_fails_closed(
    database: sa.engine.Engine,
) -> None:
    facts = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [{"end": "2026-09-26", "filed": "2026-11-03", "val": 1_000_000}]
                    }
                }
            }
        }
    }
    with database.begin() as conn:
        # Missing close -> fail closed
        with pytest.raises(ValueError, match="missing verified positive close"):
            fundamentals.edgar_market_cap(conn, "AAPL", facts, as_of=date(2026, 12, 29))

        # Flagged bar should not be treated as verified close
        conn.execute(
            sa.insert(daily_bars).values(
                symbol="AAPL",
                session=date(2026, 12, 28),
                open=200.0,
                close=200.0,
                source="alpaca",
                quality_flags=1,
            )
        )
        with pytest.raises(ValueError, match="missing verified positive close"):
            fundamentals.edgar_market_cap(conn, "AAPL", facts, as_of=date(2026, 12, 29))

        # Verified bar succeeds
        conn.execute(
            sa.insert(daily_bars).values(
                symbol="AAPL",
                session=date(2026, 12, 27),
                open=248.0,
                close=250.0,
                source="alpaca",
                quality_flags=0,
            )
        )
        mkt_cap, shares, close, close_date = fundamentals.edgar_market_cap(
            conn, "AAPL", facts, as_of=date(2026, 12, 29)
        )
        assert mkt_cap == 250_000_000.0
        assert shares == 1_000_000.0
        assert close == 250.0
        assert close_date == date(2026, 12, 27)

        # Missing shares -> fail closed
        with pytest.raises(ValueError, match="EntityCommonStockSharesOutstanding"):
            fundamentals.edgar_market_cap(conn, "AAPL", {"facts": {}}, as_of=date(2026, 12, 29))


def test_screen_and_record_persists_verdict_row() -> None:
    conn = MagicMock()
    conn.execute.return_value.scalar_one.return_value = 42
    snap = fundamentals.from_edgar_companyfacts(
        "MSFT",
        {"facts": {"us-gaap": {}}},
        market_cap=1000.0,
        as_of=date(2026, 6, 30),
    )
    verdict, row_id = fundamentals.screen_and_record(conn, snap, source="edgar")
    assert verdict.allowed is True
    assert row_id == 42
    assert conn.execute.called
