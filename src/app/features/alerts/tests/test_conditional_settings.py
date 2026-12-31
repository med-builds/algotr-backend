from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.audit import AuditLog
from app.features.alerts.service import AlertCenter, Mail
from app.main import app


def test_stale_alert_settings_cannot_resurrect_deleted_or_fired_price_alerts(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    center = AlertCenter(
        Mail(),
        tmp_path / "alerts.json",
        tmp_path / "alerts.jsonl",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))),
    )
    log = AuditLog(tmp_path / "audit.jsonl")
    monkeypatch.setattr(app.state, "alerts", center, raising=False)
    monkeypatch.setattr(app.state, "audit", log, raising=False)
    added = client.post("/alerts/price", json={"symbol": "SPUS", "above": True, "price": 100})
    assert added.status_code == 200
    current = client.get("/alerts/settings").json()
    tag = current["settings_revision"]
    client.delete("/alerts/price/" + added.json()["id"])
    stale = client.put("/alerts/settings", json=current["settings"], headers={"If-Match": tag})
    assert stale.status_code == 412
    assert center.settings().prices == []
    assert client.put("/alerts/settings", json=current["settings"]).status_code == 428
    assert log.entries() == []

    fresh = client.get("/alerts/settings").json()
    saved = client.put(
        "/alerts/settings",
        json={**fresh["settings"], "webhook_url": None, "rules": {}},
        headers={"If-Match": fresh["settings_revision"]},
    )
    assert saved.status_code == 200
    assert saved.json()["settings_revision"] != tag
    assert len(log.entries()) == 1
