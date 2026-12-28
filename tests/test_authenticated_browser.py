"""Opt-in real frontend + Caddy + FastAPI, with isolated database and no broker traffic."""

import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from starlette.responses import FileResponse, Response
from starlette.types import Receive, Scope, Send

from app.core import auth
from app.core.broker import get_trading_client
from app.core.limits import LimitStore
from app.features.alerts.service import AlertCenter, Mail
from app.features.risk.sectors import SectorMap
from app.features.systematic.automation import Automation
from app.features.systematic.runs import BacktestDesk
from app.features.systematic.tests.support import SETTINGS
from app.features.systematic.tests.test_router import automation, market  # noqa: F401
from app.main import app

FRONTEND = os.getenv("ALGOTR_FRONTEND_DIR")
CADDY = shutil.which("caddy")
NODE = shutil.which("node")

CONTRACTS = {
    "/account",
    "/positions",
    "/systematic/overview",
    "/systematic/automation",
    "/settings/limits",
    "/alerts/settings",
    "/risk/summary",
    "/systematic/backtests",
    "/systematic/ai-benchmarks",
    "/systematic/execution-trace",
    "/intelligence/decisions",
    "/systematic/readiness",
}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(
    not (FRONTEND and CADDY and NODE),
    reason="Set ALGOTR_FRONTEND_DIR for opt-in built frontend/Caddy/Node browser integration",
)
def test_authenticated_browser(
    client: TestClient,
    database: Engine,
    automation: Automation,  # noqa: F811
    market: dict[str, str],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert FRONTEND and CADDY and NODE
    frontend = Path(FRONTEND).resolve()
    dist = frontend / "dist"
    assert (dist / "index.html").is_file(), "Build frontend before running"
    token = uuid4().hex
    monkeypatch.setattr(
        auth, "get_settings", lambda: SETTINGS.model_copy(update={"api_auth_token": token})
    )
    app.dependency_overrides[get_trading_client] = lambda: automation.trading
    automation.trading.get_account.return_value["account_number"] = "PAfixture"  # type: ignore[attr-defined]
    automation.trading.submit_order.side_effect = AssertionError("Orders forbidden")  # type: ignore[attr-defined]
    monkeypatch.setattr(app.state, "automation", automation, raising=False)
    monkeypatch.setattr(app.state, "audit", automation.audit, raising=False)
    monkeypatch.setattr(
        app.state, "limits", LimitStore(SETTINGS, tmp_path / "limits.json"), raising=False
    )
    monkeypatch.setattr(app.state, "sectors", SectorMap(tmp_path / "sectors.csv"), raising=False)
    center = AlertCenter(Mail(), tmp_path / "alerts.json", tmp_path / "alerts.jsonl")
    monkeypatch.setattr(app.state, "alerts", center, raising=False)
    desk = BacktestDesk(
        automation.stocks, automation.crypto, automation.audit, tmp_path / "backtests.json"
    )
    monkeypatch.setattr(app.state, "backtests", desk, raising=False)
    reads: list[str] = []
    writes: list[str] = []

    async def serve(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        path = scope["path"]
        if scope["method"] not in ("GET", "HEAD"):
            writes.append(path)
            await Response(status_code=405)(scope, receive, send)
        elif path.startswith("/ui/"):
            candidate = (dist / path.removeprefix("/ui/")).resolve()
            if not candidate.is_relative_to(dist) or not candidate.is_file():
                candidate = dist / "index.html"
            await FileResponse(candidate)(scope, receive, send)
        elif path in CONTRACTS:
            reads.append(path)
            await app(scope, receive, send)
        else:
            # Out-of-scope services have no live dependencies in this fixture.
            await Response(status_code=503)(scope, receive, send)

    upstream, gateway = free_port(), free_port()
    assert upstream != gateway
    server = uvicorn.Server(
        uvicorn.Config(serve, host="127.0.0.1", port=upstream, lifespan="off", log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        source = Path("deploy/oracle/Caddyfile").read_text()
        config = tmp_path / "Caddyfile"
        config.write_text(
            "{\n admin off\n}\n" + source.replace("frontend:80", f"127.0.0.1:{upstream}")
        )
        origin = f"http://127.0.0.1:{gateway}"
        password = uuid4().hex
        password_hash = subprocess.check_output(  # noqa: S603
            [CADDY, "hash-password", "--plaintext", password], text=True
        ).strip()
        env = {
            **os.environ,
            "CADDY_SITE": origin,
            "CADDY_USER": "fixture",
            "CADDY_PASSWORD_HASH": password_hash,
            "API_AUTH_TOKEN": token,
        }
        with (tmp_path / "caddy.log").open("w") as log:
            process = subprocess.Popen(  # noqa: S603
                [CADDY, "run", "--adapter", "caddyfile", "--config", str(config)],
                env=env,
                stdout=log,
                stderr=log,
            )
            try:
                for _ in range(80):
                    try:
                        if httpx.get(origin + "/account", trust_env=False).status_code == 401:
                            break
                    except httpx.TransportError:
                        time.sleep(0.1)
                else:
                    pytest.fail("Local gateway did not start")
                runner_env = {
                    **os.environ,
                    "ALGOTR_PAPER_URL": origin,
                    "ALGOTR_BASIC_USER": "fixture",
                    "ALGOTR_BASIC_PASSWORD": password,
                }
                runner_env.pop("ALGOTR_API_TOKEN", None)
                result = subprocess.run(  # noqa: S603
                    [NODE, "scripts/paper-browser-smoke.mjs"],
                    cwd=frontend,
                    env=runner_env,
                    capture_output=True,
                    text=True,
                    timeout=240,
                    check=False,
                )
                assert result.returncode == 0, result.stderr
                assert set(reads) >= CONTRACTS
                assert not writes
                automation.trading.submit_order.assert_not_called()  # type: ignore[attr-defined]
                print(result.stdout)  # noqa: T201
                print(f"{len(reads)} actual backend reads; no writes or broker orders")  # noqa: T201
            finally:
                process.terminate()
                process.wait(timeout=10)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        desk.stop()
        center.client.close()
