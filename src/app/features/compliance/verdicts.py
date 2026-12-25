"""Append-only bi-temporal repository for `platform.compliance_verdicts`."""

import math
from datetime import date

import sqlalchemy as sa
from sqlalchemy.engine import Connection, Row

from app.core.tables import compliance_verdicts
from app.features.compliance.standards import ShariahVerdict, StandardName


def _ratio(verdict: ShariahVerdict, name: str) -> float | None:
    for check in verdict.ratios:
        if check.name == name:
            return check.value
    return None


def _rationale_text(verdict: ShariahVerdict) -> str:
    return "; ".join(verdict.reasons) if verdict.reasons else "All checks passed"


def _same_optional_float(left: float | None, right: float | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)


def record_verdict(
    connection: Connection,
    verdict: ShariahVerdict,
    *,
    source: str,
) -> int:
    """Append an immutable Shariah verdict row and return its generated ID."""
    rationale = _rationale_text(verdict)
    result = connection.execute(
        sa.insert(compliance_verdicts)
        .values(
            symbol=verdict.symbol.upper(),
            standard=verdict.standard,
            as_of=verdict.as_of,
            status=verdict.status,
            allowed=verdict.allowed,
            business_passed=verdict.business_passed,
            debt_ratio=_ratio(verdict, "debt"),
            cash_ratio=_ratio(verdict, "cash_and_interest"),
            receivables_ratio=_ratio(verdict, "receivables"),
            impure_income_ratio=_ratio(verdict, "impure_income"),
            min_headroom=verdict.min_headroom,
            source=source,
            rationale=rationale,
        )
        .returning(compliance_verdicts.c.id)
    )
    return int(result.scalar_one())


def record_verdict_if_changed(
    connection: Connection,
    verdict: ShariahVerdict,
    *,
    source: str,
) -> int:
    """Persist a verdict only when the latest verdict for `(symbol, standard)` differs."""
    symbol = verdict.symbol.upper()
    rationale = _rationale_text(verdict)
    latest = connection.execute(
        sa.select(compliance_verdicts)
        .where(
            compliance_verdicts.c.symbol == symbol,
            compliance_verdicts.c.standard == verdict.standard,
        )
        .order_by(
            compliance_verdicts.c.as_of.desc(),
            compliance_verdicts.c.recorded_at.desc(),
            compliance_verdicts.c.id.desc(),
        )
        .limit(1)
    ).one_or_none()
    if (
        latest is not None
        and latest.as_of == verdict.as_of
        and latest.status == verdict.status
        and bool(latest.allowed) == verdict.allowed
        and bool(latest.business_passed) == verdict.business_passed
        and _same_optional_float(latest.debt_ratio, _ratio(verdict, "debt"))
        and _same_optional_float(latest.cash_ratio, _ratio(verdict, "cash_and_interest"))
        and _same_optional_float(latest.receivables_ratio, _ratio(verdict, "receivables"))
        and _same_optional_float(latest.impure_income_ratio, _ratio(verdict, "impure_income"))
        and _same_optional_float(latest.min_headroom, verdict.min_headroom)
        and latest.source == source
        and latest.rationale == rationale
    ):
        return int(latest.id)
    return record_verdict(connection, verdict, source=source)


def verdict_as_of(
    connection: Connection,
    symbol: str,
    standard: StandardName,
    as_of: date,
) -> Row[object] | None:
    """Return the latest verdict effective on or before `as_of` (point-in-time safe)."""
    return connection.execute(
        sa.select(compliance_verdicts)
        .where(
            compliance_verdicts.c.symbol == symbol.upper(),
            compliance_verdicts.c.standard == standard,
            compliance_verdicts.c.as_of <= as_of,
        )
        .order_by(compliance_verdicts.c.as_of.desc(), compliance_verdicts.c.recorded_at.desc())
        .limit(1)
    ).one_or_none()
