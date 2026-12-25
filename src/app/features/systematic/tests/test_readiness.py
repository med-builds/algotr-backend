from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from app.core import breakers, data_quality, registry, tables
from app.core.broker import get_trading_client
from app.features.models import health
from app.features.systematic import readiness
from app.features.systematic.automation import Automation
from app.features.systematic.nav import Book
from app.features.systematic.router import get_automation
from app.features.systematic.schemas import AutomationConfig, AutomationStatus
from app.features.systematic.tests.support import SETTINGS, trading_with
from app.main import app


def by_name(checks: list[readiness.ReadinessCheck]) -> dict[str, readiness.ReadinessCheck]:
    return {item.name: item for item in checks}


def seed_clear_db(database: Engine, symbols: set[str], now: datetime, tmp_path: Path) -> None:
    weights = tmp_path / "ppo.zip"
    weights.write_bytes(b"weights")
    ver_id = uuid4()
    with database.begin() as conn:
        for name, value in (
            ("node", {"state": "running", "node": "node-1", "mode": "paper"}),
            ("heartbeat", {"open_orders": 0, "waiting": 0}),
        ):
            conn.execute(sa.insert(tables.node_status).values(name=name, value=value, updated=now))
        conn.execute(sa.insert(tables.trading_state).values(id=1, halted=False))
        health.write(
            conn,
            {
                "ppo": health.StrategyHealth(
                    subject="ppo",
                    failure_type="none",
                    factor=1.0,
                    reason="Every measure within its bounds",
                    since=now,
                    updated=now,
                )
            },
        )
        registry.register(
            conn,
            "ppo-v1",
            "ppo",
            "rl_agent",
            "2023-01-01..2026-01-01",
            {"seed": 1},
            str(weights),
            {"gates": [{"name": "admitted", "passed": True}]},
            strategy="ai-ensemble",
            feature_version={"agent_features": "abc"},
        )
        registry.promote(conn, "ppo-v1", "gate: 30-session shadow", "Passed")
        conn.execute(
            sa.insert(tables.strategy_versions).values(
                id=ver_id,
                strategy="halal-etf-trend",
                code_hash="abc",
                params={"name": "halal-etf-trend"},
                engine="vector",
            )
        )
        conn.execute(
            sa.insert(tables.strategies).values(
                name="halal-etf-trend",
                stage="canary",
                version_id=ver_id,
                stage_since=now - timedelta(days=5),
            )
        )
        for symbol in sorted(symbols):
            session = data_quality.last_finished(symbol, now) or (now - timedelta(days=1)).date()
            conn.execute(
                sa.insert(tables.daily_bars).values(
                    symbol=symbol,
                    session=session,
                    open=100.0,
                    close=100.5,
                    source="test",
                    quality_flags=0,
                    updated=now,
                )
            )
            conn.execute(
                sa.insert(tables.compliance_verdicts).values(
                    symbol=symbol,
                    standard="AAOIFI_21",
                    as_of=now.date(),
                    status="watch" if "/" in symbol else "compliant",
                    allowed=True,
                    business_passed=True,
                    source="test",
                    rationale="Verified",
                    recorded_at=now,
                )
            )


def test_database_checks_all_clear_with_valid_shariah_drift_lifecycle_and_bars(
    database: Engine, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    symbols = {"AAPL", "BTC/USD", "HLAL", "SPUS"}
    seed_clear_db(database, symbols, now, tmp_path)

    with database.connect() as conn:
        checks = by_name(readiness.database_checks(conn, symbols, now))

    assert checks["Trading node"].state == "clear"
    assert checks["Independent breakers"].state == "clear"
    assert checks["Model drift"].state == "clear"
    assert checks["Model registry"].state == "clear"
    assert checks["Strategy lifecycle"].state == "clear"
    assert checks["Market data"].state == "clear"
    assert checks["Shariah evidence"].state == "clear"


def test_database_checks_report_shariah_drift_lifecycle_and_node_blockers(
    database: Engine, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    symbols = {"AAPL", "BTC/USD", "HLAL", "SPUS"}
    seed_clear_db(database, symbols, now, tmp_path)

    with database.begin() as conn:
        # Missing verdict for BTC/USD, denied verdict for AAPL
        conn.execute(
            sa.delete(tables.compliance_verdicts).where(
                tables.compliance_verdicts.c.symbol.in_(["BTC/USD", "AAPL"])
            )
        )
        conn.execute(
            sa.insert(tables.compliance_verdicts).values(
                symbol="AAPL",
                standard="AAOIFI_21",
                as_of=now.date(),
                status="breached_freeze_buys",
                allowed=False,
                business_passed=True,
                source="sec_edgar_xbrl",
                rationale="Debt ratio above 33%",
                recorded_at=now,
            )
        )
        # Statistical drift -> degraded; then technical -> blocked
        health.write(
            conn,
            {
                "sac": health.StrategyHealth(
                    subject="sac",
                    failure_type="statistical",
                    factor=0.5,
                    reason="Sharpe -3.4",
                    since=now,
                    updated=now,
                )
            },
        )
        conn.execute(
            sa.update(tables.strategies)
            .where(tables.strategies.c.name == "halal-etf-trend")
            .values(stage="validated")
        )
        conn.execute(
            sa.update(tables.daily_bars)
            .where(tables.daily_bars.c.symbol == "SPUS")
            .values(updated=now - timedelta(hours=3))
        )

    with database.connect() as conn:
        checks = by_name(readiness.database_checks(conn, symbols, now))
        assert checks["Shariah evidence"].state == "blocked"
        assert "Denied: AAPL" in checks["Shariah evidence"].detail
        assert "No current verdict: BTC/USD" in checks["Shariah evidence"].detail
        assert checks["Model drift"].state == "degraded"
        assert "sac" in checks["Model drift"].detail
        assert checks["Strategy lifecycle"].state == "unknown"
        assert checks["Market data"].state == "unknown"
        assert "SPUS" in checks["Market data"].detail

    with database.begin() as conn:
        health.write(
            conn,
            {
                "ppo": health.StrategyHealth(
                    subject="ppo",
                    failure_type="technical",
                    factor=0.0,
                    reason="Replay divergence",
                    since=now,
                    updated=now,
                )
            },
        )
        breakers.set_switch(conn, "global", "global", True, "drill", "manual", now)
        conn.execute(
            sa.update(tables.node_status)
            .where(tables.node_status.c.name == "node")
            .values(value={"state": "running", "node": "node-1", "mode": "live"})
        )

    with database.connect() as conn:
        blocked = by_name(readiness.database_checks(conn, symbols, now))
        assert blocked["Model drift"].state == "blocked"
        assert blocked["Independent breakers"].state == "blocked"
        assert blocked["Trading node"].state == "blocked"


def test_assess_preserves_automation_and_order_authorization_gates(
    database: Engine, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    symbols = {"AAPL", "SPUS"}
    seed_clear_db(database, symbols, now, tmp_path)

    with database.connect() as conn:
        db_checks = readiness.database_checks(conn, symbols, now)

    dry_status = AutomationStatus(
        config=AutomationConfig(mode="dry-run"),
        next_run=None,
        halted=None,
        book=Book(),
        books={},
        runs=[],
    )
    dry_ready = readiness.assess(dry_status, False, db_checks, now)
    dry_map = by_name(dry_ready.checks)
    assert dry_map["Automation mode"].state == "blocked"
    assert dry_map["Automation mode"].detail == "dry-run"
    assert dry_map["Order authorization"].state == "unknown"
    assert dry_ready.authorization_verified is False
    assert dry_ready.state == "blocked"

    paper_status = AutomationStatus(
        config=AutomationConfig(mode="paper"),
        next_run=None,
        halted=None,
        kill_state="normal",
        book=Book(),
        books={},
        runs=[],
    )
    paper_ready = readiness.assess(
        paper_status,
        False,
        [*db_checks, readiness.check("AI ensemble gate", "clear", "Passed")],
        now,
    )
    paper_map = by_name(paper_ready.checks)
    assert all(
        check.state == "clear" for name, check in paper_map.items() if name != "Order authorization"
    )
    assert paper_map["Order authorization"].state == "unknown"
    assert paper_ready.authorization_verified is False
    # Overall state can never be "clear" because Order authorization is per-order.
    assert paper_ready.state == "unknown"


def test_readiness_endpoint_reports_ai_ensemble_gate_and_shariah_checks(
    client: TestClient,
    database: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    symbols = {"SPUS", "HLAL"}
    seed_clear_db(database, symbols, now, tmp_path)

    trading = trading_with()
    trading.get_account.return_value["account_number"] = "PAfixture"
    trading.get_account.return_value["trading_blocked"] = False
    app.dependency_overrides[get_trading_client] = lambda: trading

    automation = Automation(
        SETTINGS,
        trading,
        MagicMock(),
        MagicMock(),
        state_path=tmp_path / "automation.json",
    )
    automation.configure(AutomationConfig(mode="dry-run", strategies=["halal-etf-trend"]))
    app.dependency_overrides[get_automation] = lambda: automation

    class FakeDesk:
        def __init__(self, eligible: bool) -> None:
            self.enabled = True
            self._eligible = eligible

        def ensemble_eligible(self) -> bool:
            return self._eligible

    try:
        monkeypatch.setattr(app.state, "agents", FakeDesk(eligible=False), raising=False)
        degraded = client.get("/systematic/readiness").json()
        degraded_checks = {c["name"]: c for c in degraded["checks"]}
        assert degraded_checks["Shariah evidence"]["state"] == "clear"
        assert degraded_checks["AI ensemble gate"]["state"] == "degraded"
        assert degraded_checks["Automation mode"]["state"] == "blocked"
        assert degraded_checks["Order authorization"]["state"] == "unknown"
        assert degraded["authorization_verified"] is False

        monkeypatch.setattr(app.state, "agents", FakeDesk(eligible=True), raising=False)
        admitted = client.get("/systematic/readiness").json()
        admitted_checks = {c["name"]: c for c in admitted["checks"]}
        assert admitted_checks["AI ensemble gate"]["state"] == "clear"
        assert admitted_checks["Order authorization"]["state"] == "unknown"
        assert admitted["authorization_verified"] is False
    finally:
        app.dependency_overrides.pop(get_automation, None)
        app.dependency_overrides.pop(get_trading_client, None)
