from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from app.core.limits import LimitStore, PostgresLimitStore, RiskLimits
from app.core.settings_revision import CONDITIONAL_RESPONSES, require_revision, revision

router = APIRouter(prefix="/settings", tags=["settings"])


class RiskLimitsView(RiskLimits):
    settings_revision: str


def view(limits: RiskLimits) -> RiskLimitsView:
    return RiskLimitsView(**limits.model_dump(), settings_revision=revision(limits))


def store_of(request: Request) -> LimitStore | PostgresLimitStore:
    found: LimitStore | PostgresLimitStore = request.app.state.limits
    return found


def apply(state: Any, limits: RiskLimits) -> None:
    """Hand the limits to the parts that hold their own copy: the coin order books."""
    if hasattr(state, "book"):
        state.book.max_imbalance = limits.book_imbalance


def changed(request: Request, before: RiskLimits, after: RiskLimits) -> None:
    request.app.state.audit.record(
        "settings-change",
        {"area": "limits", "before": before.model_dump(), "after": after.model_dump()},
    )
    apply(request.app.state, after)


@router.get("/limits")
def read_limits(request: Request) -> RiskLimitsView:
    """The limits every buy is checked against now, with their write revision."""
    return view(store_of(request).get())


@router.put("/limits", responses=CONDITIONAL_RESPONSES)
def put_limits(
    request: Request, limits: RiskLimits, expected: Annotated[str, Depends(require_revision)]
) -> RiskLimitsView:
    """Save only the reviewed limits; audit the actual replaced values."""
    store = store_of(request)
    with store.lock:
        before, saved = store.replace(limits, expected)
        changed(request, before, saved)
    return view(saved)


@router.delete("/limits", responses=CONDITIONAL_RESPONSES)
def reset_limits(
    request: Request, expected: Annotated[str, Depends(require_revision)]
) -> RiskLimitsView:
    """Reset only the reviewed limits to the environment defaults."""
    store = store_of(request)
    with store.lock:
        before, after = store.replace(None, expected)
        changed(request, before, after)
    return view(after)
