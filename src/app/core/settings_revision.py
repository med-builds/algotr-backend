"""Content-based setting revisions for conditional writes, not changing runtime status."""

import hashlib
import json
from typing import Annotated, Any

from fastapi import Header, HTTPException
from pydantic import BaseModel

CONDITIONAL_RESPONSES: dict[int | str, dict[str, Any]] = {
    412: {"description": "Settings changed; reload and review before saving"},
    428: {"description": "Current settings revision required in If-Match"},
}


class StaleSettingsError(Exception):
    """The operator's reviewed settings no longer match the committed settings."""


def revision(settings: BaseModel) -> str:
    canonical = json.dumps(settings.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return '"' + hashlib.sha256(canonical.encode()).hexdigest() + '"'


def require_revision(if_match: Annotated[str | None, Header(alias="If-Match")] = None) -> str:
    if not if_match:
        raise HTTPException(
            status_code=428, detail="Reload settings and send their revision in If-Match."
        )
    return if_match


def check_revision(settings: BaseModel, expected: str | None) -> None:
    # None is reserved for trusted internal store calls, never exposed by the write routes.
    # Deliberately do not accept wildcard or weak tags for reviewed settings writes.
    if expected is not None and expected != revision(settings):
        raise StaleSettingsError("Settings changed on the server. Reload and review before saving.")
