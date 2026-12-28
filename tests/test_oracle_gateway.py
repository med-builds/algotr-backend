"""Offline integration with a real Caddy binary and a fake upstream."""

import base64
import os
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import httpx
import pytest

CADDY = shutil.which("caddy")


@pytest.mark.skipif(CADDY is None, reason="Optional Caddy binary not installed")
def test_gateway_authentication_and_origin_guard(tmp_path: Path) -> None:
    assert CADDY is not None
    token = uuid4().hex
    basic = "Basic " + base64.b64encode(b"fixture:fixture-password").decode()

    class Upstream(BaseHTTPRequestHandler):
        seen: ClassVar[list[str | None]] = []

        def respond(self) -> None:
            self.seen.append(self.headers.get("Authorization"))
            self.send_response(
                200 if self.headers.get("Authorization") == f"Bearer {token}" else 401
            )
            self.end_headers()

        do_GET = respond
        do_POST = respond

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    password_hash = subprocess.check_output(  # noqa: S603
        [CADDY, "hash-password", "--plaintext", "fixture-password"], text=True
    ).strip()
    config = tmp_path / "Caddyfile"
    source = Path("deploy/oracle/Caddyfile").read_text()
    config.write_text(
        "{\n admin off\n}\n" + source.replace("frontend:80", f"127.0.0.1:{upstream.server_port}")
    )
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
            with httpx.Client(base_url=origin, timeout=3, trust_env=False) as client:
                for _ in range(50):
                    try:
                        response = client.get("/account")
                        break
                    except httpx.TransportError:
                        time.sleep(0.1)
                else:
                    pytest.fail("Caddy did not start")
                assert response.status_code == 401
                assert (
                    client.get("/account", headers={"Authorization": f"Bearer {token}"}).status_code
                    == 401
                )
                auth = {"Authorization": basic}
                assert client.get("/account", headers=auth).status_code == 200
                assert (
                    client.get(
                        "/stream", headers={**auth, "Origin": "https://foreign.test"}
                    ).status_code
                    == 403
                )
                assert (
                    client.post(
                        "/fixture", headers={**auth, "Sec-Fetch-Site": "same-site"}
                    ).status_code
                    == 403
                )
                assert (
                    client.post(
                        "/fixture",
                        headers={**auth, "Origin": origin, "Sec-Fetch-Site": "same-origin"},
                    ).status_code
                    == 200
                )
                assert Upstream.seen == [f"Bearer {token}", f"Bearer {token}"]
        finally:
            process.terminate()
            process.wait(timeout=10)
            upstream.shutdown()
            upstream.server_close()
            thread.join(timeout=5)
