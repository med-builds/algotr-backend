"""Consolidated read-only operational evidence; never an order authorization."""

from datetime import UTC, datetime, timedelta
from typing import Literal

import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.engine import Connection

from app.bridge import node_state
from app.core import breakers, data_quality, registry
from app.core.agents import ENSEMBLE
from app.core.tables import (
    autopilot,
    compliance,
    compliance_verdicts,
    daily_bars,
    strategies,
    strategy_targets,
    strategy_versions,
    trading_state,
)
from app.features.models import health
from app.features.systematic.agents import ALGORITHMS, UNIVERSE
from app.features.systematic.catalog import STRATEGIES, configured_rules, is_crypto
from app.features.systematic.schemas import AutomationConfig, AutomationStatus, StrategySpec

CheckState = Literal["clear", "blocked", "degraded", "unknown"]


class ReadinessCheck(BaseModel):
    name: str
    state: CheckState
    detail: str
    required_for_practice: bool = True


class Readiness(BaseModel):
    state: Literal["blocked", "degraded", "unknown"]
    reasons: list[str]
    checks: list[ReadinessCheck] = []
    checked_at: datetime
    authorization_verified: Literal[False] = False


def check(name: str, state: CheckState, detail: str, *, required: bool = True) -> ReadinessCheck:
    return ReadinessCheck(name=name, state=state, detail=detail, required_for_practice=required)


def drift_check(
    name: str, current: dict[str, health.StrategyHealth], subjects: set[str], *, required: bool
) -> ReadinessCheck:
    observed = {name: item for name, item in current.items() if name in subjects}
    unhealthy = sorted(name for name, item in observed.items() if item.failure_type != "none")
    missing = sorted(subjects - observed.keys())
    problems = []
    if unhealthy:
        problems.append(", ".join(unhealthy))
    if missing:
        problems.append("No fresh drift observation: " + ", ".join(missing))
    state: CheckState = (
        "blocked"
        if health.blocked(observed)
        else "degraded"
        if unhealthy
        else "unknown"
        if missing or not observed
        else "clear"
    )
    return check(
        name,
        state,
        "; ".join(problems)
        or ("Recent monitored subjects measured" if observed else "No active subjects to monitor"),
        required=required,
    )


def market_data_check(
    connection: Connection,
    symbols: set[str],
    now: datetime,
    *,
    required: bool,
    name: str = "Market data",
) -> ReadinessCheck:
    missing, flagged = [], []
    for symbol in sorted(symbols):
        expected = data_quality.last_finished(symbol, now)
        bar = connection.execute(
            sa.select(daily_bars)
            .where(daily_bars.c.symbol == symbol, daily_bars.c.session <= (expected or now.date()))
            .order_by(daily_bars.c.session.desc())
            .limit(1)
        ).one_or_none()
        if (
            bar is None
            or expected is None
            or bar.session < expected
            or bar.updated < now - timedelta(hours=2)
        ):
            missing.append(symbol)
        elif bar.quality_flags or bar.close is None or bar.close <= 0:
            names = [
                label for bit, label in data_quality.REASONS.items() if bar.quality_flags & bit
            ]
            if bar.close is None or bar.close <= 0:
                names.append("invalid close")
            flagged.append(
                f"{symbol} ({bar.session}: {', '.join(names) or 'unrecognized quality flag'})"
            )
    return check(
        name,
        "blocked" if flagged else "unknown" if missing or not symbols else "clear",
        "; ".join(
            filter(
                None,
                [
                    "Missing/stale: " + ", ".join(missing) if missing else "",
                    "Flagged: " + ", ".join(flagged) if flagged else "",
                ],
            )
        )
        or ("Recent completed daily bars present" if symbols else "No execution or held symbols"),
        required=required,
    )


def database_checks(
    connection: Connection,
    symbols: set[str],
    now: datetime,
    config: AutomationConfig,
    *,
    ensemble_active: bool = False,
    ensemble_check: ReadinessCheck | None = None,
) -> list[ReadinessCheck]:
    # Use the same rule selection and promoted version the native execution node uses.
    candidates = set(configured_rules(config))
    stages = list(
        connection.execute(
            sa.select(strategies.c.name, strategies.c.stage, strategy_versions.c.params).join(
                strategy_versions, strategies.c.version_id == strategy_versions.c.id
            )
        )
    )
    selected = [row for row in stages if row.name in candidates]
    rules = {
        row.name: StrategySpec.model_validate(row.params)
        for row in selected
        if row.stage in ("canary", "live")
    }
    rules = {name: spec for name, spec in rules.items() if config.crypto or not is_crypto(spec)}
    # Account holdings and existing API-sourced targets remain in scope even when
    # their former rule is no longer selected; they can require protective exits.
    symbols = symbols | {symbol for spec in rules.values() for symbol in spec.universe}
    targets = list(
        connection.execute(
            sa.select(strategy_targets.c.strategy, strategy_targets.c.weights).where(
                strategy_targets.c.source == "api"
            )
        )
    )
    for target in targets:
        symbols.update(target.weights)
    ensemble_active = ensemble_active or any(target.strategy == ENSEMBLE for target in targets)
    if ensemble_active:
        symbols.update(UNIVERSE)
    subjects = set(rules) | (set(ALGORITHMS) if ensemble_active else set())
    node = node_state.health(connection, now)
    published = connection.execute(sa.select(autopilot.c.rule_names)).scalar_one_or_none()
    scope_published = published is not None and set(published) == candidates
    stopped = breakers.stopped(connection)
    halted = connection.execute(sa.select(trading_state.c.halted)).scalar_one_or_none()
    active = [item.name for item in breakers.read(connection).values() if item.state != "closed"]
    paused = breakers.paused(connection)
    current = health.read(connection, now)
    subjects.update(target.strategy for target in targets if target.strategy in current)
    if ensemble_active and ENSEMBLE in current:
        subjects.add(ENSEMBLE)
    deployed = [
        item for item in registry.listed(connection) if item.deployment_stage == "production"
    ]
    lifecycle_detail = (
        ", ".join(f"{row.name}: {row.stage}" for row in selected)
        or "No configured lifecycle records"
    )
    if not rules:
        lifecycle_detail += (
            "; no configured rule is at canary/live. "
            "Validation and shadow-fill gates must pass first."
        )
    checks = [
        check(
            "Trading node",
            "blocked"
            if not node.up or node.mode != "paper"
            else "clear"
            if scope_published
            else "unknown",
            f"{node.state}; environment: {node.mode or 'unknown'}"
            + ("" if scope_published else "; current rule selection not yet published to the node"),
        ),
        check(
            "Independent breakers",
            "blocked" if stopped or halted else "degraded" if active or paused else "clear",
            stopped
            or (
                "Trading state halted"
                if halted
                else ", ".join([*active, *paused]) or "No active breaker reported"
            ),
        ),
        drift_check("Model drift", current, subjects, required=bool(subjects)),
        check(
            "Model registry",
            "unknown" if not deployed else "clear",
            f"{len(deployed)} registered production model(s); forward eligibility is separate",
            required=ensemble_active,
        ),
        check(
            "Strategy lifecycle",
            "clear" if rules else "unknown",
            lifecycle_detail,
        ),
    ]
    other = set(current) - subjects
    if other:
        checks.append(drift_check("Research model drift", current, other, required=False))
    if ensemble_check is not None:
        detail = ensemble_check.detail
        if not ensemble_active:
            detail += "; ensemble is not an active execution source"
        checks.append(
            ensemble_check.model_copy(
                update={"required_for_practice": ensemble_active, "detail": detail}
            )
        )
    denied, unverified = [], []
    for symbol in sorted(symbols):
        verdict = connection.execute(
            sa.select(compliance_verdicts)
            .where(
                compliance_verdicts.c.symbol == symbol,
                compliance_verdicts.c.standard == "AAOIFI_21",
                compliance_verdicts.c.as_of <= now.date(),
                compliance_verdicts.c.recorded_at <= now,
            )
            .order_by(
                compliance_verdicts.c.as_of.desc(),
                compliance_verdicts.c.recorded_at.desc(),
                compliance_verdicts.c.id.desc(),
            )
            .limit(1)
        ).one_or_none()
        legacy = connection.execute(
            sa.select(compliance).where(compliance.c.symbol == symbol)
        ).one_or_none()
        if (verdict is not None and not verdict.allowed) or (
            legacy is not None and not legacy.allowed
        ):
            denied.append(symbol)
        elif verdict is None:
            unverified.append(symbol)
    checks.append(market_data_check(connection, symbols, now, required=bool(symbols)))
    research_symbols = {
        symbol for spec in STRATEGIES.values() for symbol in spec.universe
    } - symbols
    if research_symbols:
        checks.append(
            market_data_check(
                connection, research_symbols, now, required=False, name="Research market data"
            )
        )
    checks.append(
        check(
            "Shariah evidence",
            "blocked" if denied else "unknown" if unverified or not symbols else "clear",
            "; ".join(
                filter(
                    None,
                    [
                        "Denied: " + ", ".join(denied) if denied else "",
                        "No current verdict: " + ", ".join(unverified) if unverified else "",
                    ],
                )
            )
            or (
                "Recorded eligibility only; per-order screening remains mandatory"
                if symbols
                else "No execution or held symbols"
            ),
            required=bool(symbols),
        )
    )
    return checks


def assess(
    status: AutomationStatus,
    broker_blocked: bool | None,
    extra: list[ReadinessCheck] | None = None,
    now: datetime | None = None,
) -> Readiness:
    checks = [
        check(
            "Automation mode",
            "clear" if status.config.mode == "paper" else "blocked",
            status.config.mode,
        ),
        check(
            "Automation halt",
            "blocked" if status.halted else "clear",
            status.halted or "No halt reported",
        ),
        check(
            "Drawdown protection",
            "blocked"
            if status.kill_state in ("defensive", "flatten")
            else "clear"
            if status.kill_state == "normal"
            else "degraded",
            status.kill_state,
        ),
        check(
            "Broker restriction",
            "unknown" if broker_blocked is None else "blocked" if broker_blocked else "clear",
            "Broker status unavailable"
            if broker_blocked is None
            else "Trading blocked"
            if broker_blocked
            else "No restriction reported",
        ),
        *(extra or []),
        check(
            "Order authorization",
            "unknown",
            "Independent cash, long-only, Shariah and risk checks are required for each order",
        ),
    ]
    state: Literal["blocked", "degraded", "unknown"] = (
        "blocked"
        if any(item.state == "blocked" and item.required_for_practice for item in checks)
        else "degraded"
        if any(item.state == "degraded" and item.required_for_practice for item in checks)
        else "unknown"
    )
    return Readiness(
        state=state,
        reasons=[f"{item.name}: {item.detail}" for item in checks if item.state != "clear"],
        checks=checks,
        checked_at=now or datetime.now(UTC),
    )
