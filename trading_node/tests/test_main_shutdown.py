import asyncio
import gc
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from nautilus_trader.common import Environment
from nautilus_trader.config import InstrumentProviderConfig
from nautilus_trader.live import LiveNode
from nautilus_trader.model import InstrumentId, TraderId
from nautilus_trader.trading import Strategy

from app.core.settings import Settings
from trading_node import factory, main
from trading_node.alpaca_adapter import data_client, execution_client, factories, streams
from trading_node.alpaca_adapter.config import AlpacaDataClientConfig, AlpacaExecClientConfig
from trading_node.alpaca_adapter.constants import ALPACA
from trading_node.alpaca_adapter.data_client import AlpacaDataClient, DataFeedThread
from trading_node.alpaca_adapter.execution_client import AlpacaExecutionClient
from trading_node.alpaca_adapter.factories import (
    AlpacaDataClientFactory,
    AlpacaExecutionClientFactory,
)
from trading_node.alpaca_adapter.providers import AlpacaInstrumentProvider
from trading_node.alpaca_adapter.tests import fakes


@pytest.fixture(autouse=True)
def collect_cycles() -> Iterator[None]:
    yield
    gc.collect()


def test_streams_stop_timeout_is_bounded() -> None:
    assert streams.STOP_TIMEOUT_SECONDS == 2.0


def test_venue_node_sets_fast_shutdown_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, Any] = {}
    real_builder = LiveNode.builder

    class BuilderProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def with_delay_post_stop_secs(self, secs: int) -> Any:
            recorded["delay_post_stop_secs"] = secs
            self._inner = self._inner.with_delay_post_stop_secs(secs)
            return self

        def with_timeout_disconnection_secs(self, secs: int) -> Any:
            recorded["timeout_disconnection_secs"] = secs
            self._inner = self._inner.with_timeout_disconnection_secs(secs)
            return self

        def __getattr__(self, name: str) -> Any:
            attr = getattr(self._inner, name)
            if not callable(attr):
                return attr

            def forward(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                if result is self._inner or type(result) is type(self._inner):
                    self._inner = result
                    return self
                return result

            return forward

    monkeypatch.setattr(
        LiveNode, "builder", staticmethod(lambda *a, **k: BuilderProxy(real_builder(*a, **k)))
    )
    settings = Settings(alpaca_api_key="PKfixture", alpaca_api_secret="fixture", alpaca_paper=True)
    node = factory.venue_node(settings, [])
    try:
        assert recorded == {"delay_post_stop_secs": 2, "timeout_disconnection_secs": 5}
        assert recorded["timeout_disconnection_secs"] > streams.STOP_TIMEOUT_SECONDS
    finally:
        node.dispose()
        del node


def test_data_client_disconnect_stops_feeds_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    class SlowThread:
        def __init__(self) -> None:
            self.stopped = 0

        def stop(self) -> None:
            time.sleep(0.25)
            self.stopped += 1

    monkeypatch.setattr(data_client, "StockHistoricalDataClient", lambda *a: MagicMock())
    monkeypatch.setattr(data_client, "CryptoHistoricalDataClient", lambda *a: MagicMock())
    client = AlpacaDataClient(
        name="ALPACA",
        config=AlpacaDataClientConfig(api_key="PKfixture", alpaca_paper=True, api_secret="fixture"),
        cache=MagicMock(),
        clock=MagicMock(),
        instrument_provider=MagicMock(spec=AlpacaInstrumentProvider),
    )
    stock_thread = SlowThread()
    crypto_thread = SlowThread()
    client._feeds = {
        False: DataFeedThread(MagicMock(), stock_thread),  # type: ignore[arg-type]
        True: DataFeedThread(MagicMock(), crypto_thread),  # type: ignore[arg-type]
    }
    started = time.monotonic()
    asyncio.run(client._disconnect())
    elapsed = time.monotonic() - started
    assert elapsed < 0.45
    assert stock_thread.stopped == 1 and crypto_thread.stopped == 1
    assert client._feeds == {}


def test_run_node_stops_cleanly_and_idempotently_on_sigterm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=main.logger.name)
    node = (
        LiveNode.builder("TEST-NODE", TraderId("TEST-SHUTDOWN-001"), Environment.LIVE)
        .with_delay_post_stop_secs(0)
        .with_timeout_disconnection_secs(1)
        .build()
    )

    async def scenario(target: LiveNode) -> float:
        async def send_sigterm() -> None:
            await asyncio.sleep(0.15)
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

        trigger = asyncio.create_task(send_sigterm())
        started = time.monotonic()
        await main.run_node(target)
        elapsed = time.monotonic() - started
        await trigger
        return elapsed

    try:
        elapsed = asyncio.run(scenario(node))
    finally:
        node.dispose()
        del node

    assert elapsed < 3.0
    messages = [r.message for r in caplog.records if "stopping trading node" in r.message]
    assert messages == ["Received SIGTERM; stopping trading node..."]


def test_main_exits_cleanly_on_sigterm_subprocess(tmp_path: Path) -> None:
    status_log = tmp_path / "status.jsonl"
    script = """
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNode
from nautilus_trader.model import TraderId
from trading_node import main as node_main

status_path = Path(sys.argv[1])

class FakeWriter:
    def start(self):
        status_path.write_text("")
    def status(self, name, value, announce=False):
        with status_path.open("a") as f:
            f.write(json.dumps({"name": name, "value": value, "announce": announce}) + "\\n")
    def flush(self):
        with status_path.open("a") as f:
            f.write(json.dumps({"event": "flushed"}) + "\\n")
    def stop(self):
        with status_path.open("a") as f:
            f.write(json.dumps({"event": "stopped_writer"}) + "\\n")

def fake_factory(*_args):
    return (
        LiveNode.builder("TEST-SUBPROC", TraderId("TEST-SUBPROC-001"), Environment.LIVE)
        .with_delay_post_stop_secs(0)
        .with_timeout_disconnection_secs(1)
        .build()
    )

node_main.TradingClient = lambda *a, **k: MagicMock()
node_main.check_mode = lambda *a, **k: None
node_main.known_instruments = lambda *_a: set()
node_main.metrics.serve = lambda *_a: None
node_main.engine = lambda: MagicMock()
node_main.StateWriter = lambda *a, **k: FakeWriter()
node_main.load = lambda *_a: fake_factory
node_main.main()
"""
    backend_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "NODE_MODE": "live",
        "ALPACA_API_KEY": "PKfixture",
        "ALPACA_API_SECRET": "fixture",
        "ALPACA_TRADING_MODE": "paper",
        "ALPACA_PAPER": "true",
        "PYTHONPATH": f"{backend_root / 'src'}{os.pathsep}{backend_root}",
    }
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", script, str(status_log)],
        cwd=backend_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if status_log.exists() and '"starting"' in status_log.read_text():
                break
            if proc.poll() is not None:
                out, err = proc.communicate()
                pytest.fail(f"Subprocess exited early ({proc.returncode}): {out}\n{err}")
            time.sleep(0.05)
        else:
            pytest.fail("Subprocess did not reach starting state")
        # Allow run_node to enter await node.run_async() and register SIGTERM
        time.sleep(0.3)
        started = time.monotonic()
        proc.terminate()
        returncode = proc.wait(timeout=5.0)
        elapsed = time.monotonic() - started
        stdout, stderr = proc.communicate()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert returncode == 0, f"stderr: {stderr}\nstdout: {stdout}"
    assert elapsed < 5.0
    assert "Received SIGTERM; stopping trading node..." in stderr
    events = [json.loads(line) for line in status_log.read_text().splitlines() if line]
    assert any(e.get("value", {}).get("state") == "stopped" for e in events)
    assert {"event": "flushed"} in events
    assert {"event": "stopped_writer"} in events


def test_clients_disconnect_clear_state_on_stream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingThread:
        def __init__(self) -> None:
            self.stopped = 0

        def stop(self) -> None:
            self.stopped += 1
            raise RuntimeError("stream stop failed")

    class HealthyThread:
        def __init__(self) -> None:
            self.stopped = 0

        def stop(self) -> None:
            self.stopped += 1

    monkeypatch.setattr(data_client, "StockHistoricalDataClient", lambda *a: MagicMock())
    monkeypatch.setattr(data_client, "CryptoHistoricalDataClient", lambda *a: MagicMock())
    dclient = AlpacaDataClient(
        name="ALPACA",
        config=AlpacaDataClientConfig(api_key="PKfixture", alpaca_paper=True, api_secret="fixture"),
        cache=MagicMock(),
        clock=MagicMock(),
        instrument_provider=MagicMock(spec=AlpacaInstrumentProvider),
    )
    failing_feed = FailingThread()
    healthy_feed = HealthyThread()
    dclient._feeds = {
        False: DataFeedThread(MagicMock(), failing_feed),  # type: ignore[arg-type]
        True: DataFeedThread(MagicMock(), healthy_feed),  # type: ignore[arg-type]
    }
    asyncio.run(dclient._disconnect())
    assert failing_feed.stopped == 1
    assert healthy_feed.stopped == 1
    assert dclient._feeds == {}

    eclient = AlpacaExecutionClient(
        name="ALPACA",
        config=AlpacaExecClientConfig(api_key="PKfixture", alpaca_paper=True, api_secret="fixture"),
        cache=MagicMock(),
        clock=MagicMock(),
        trader_id=TraderId("TEST-001"),
        instrument_provider=MagicMock(spec=AlpacaInstrumentProvider),
        trading=MagicMock(),
    )
    failing_updates = FailingThread()
    eclient._updates = failing_updates  # type: ignore[assignment]
    asyncio.run(eclient._disconnect())
    assert failing_updates.stopped == 1
    assert eclient._updates is None


def test_live_node_disconnects_slow_alpaca_clients_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    class SlowBlockingStream(fakes.FakeStream):
        def __init__(self) -> None:
            super().__init__()
            self.release = threading.Event()

        def run(self) -> None:
            self.release.wait(timeout=10.0)

        def stop(self) -> None:
            # Leave the thread blocked so StreamThread.stop() exercises the full
            # STOP_TIMEOUT_SECONDS join window on shutdown.
            self.stops += 1

    class QuoteSubscriber(Strategy):
        def on_start(self) -> None:
            self.subscribe_quotes(InstrumentId.from_str("AAPL.ALPACA"))
            self.subscribe_quotes(InstrumentId.from_str("BTC/USD.ALPACA"))

    trading = fakes.fake_trading()
    trading_stream = SlowBlockingStream()
    stock_stream = SlowBlockingStream()
    crypto_stream = SlowBlockingStream()
    stock_history, crypto_history = fakes.fake_history()

    monkeypatch.setattr(factories, "TradingClient", lambda *a, **k: trading)
    monkeypatch.setattr(execution_client, "TradingStream", lambda *a, **k: trading_stream)
    monkeypatch.setattr(data_client, "StockDataStream", lambda *a, **k: stock_stream)
    monkeypatch.setattr(data_client, "CryptoDataStream", lambda *a, **k: crypto_stream)
    monkeypatch.setattr(data_client, "StockHistoricalDataClient", lambda *a: stock_history)
    monkeypatch.setattr(data_client, "CryptoHistoricalDataClient", lambda *a: crypto_history)

    built_clients: dict[str, Any] = {}
    real_data_create = AlpacaDataClientFactory.create
    real_exec_create = AlpacaExecutionClientFactory.create

    def capture_data_create(**kwargs: Any) -> AlpacaDataClient:
        created = real_data_create(**kwargs)
        built_clients["data"] = created
        return created

    def capture_exec_create(**kwargs: Any) -> AlpacaExecutionClient:
        created = real_exec_create(**kwargs)
        built_clients["exec"] = created
        return created

    monkeypatch.setattr(AlpacaDataClientFactory, "create", staticmethod(capture_data_create))
    monkeypatch.setattr(AlpacaExecutionClientFactory, "create", staticmethod(capture_exec_create))

    provider = InstrumentProviderConfig(load_ids=["AAPL.ALPACA", "BTC/USD.ALPACA"])
    node = (
        LiveNode.builder("TEST-SLOW-DISCONNECT", TraderId("TEST-SLOW-001"), Environment.LIVE)
        .with_delay_post_stop_secs(0)
        .with_timeout_disconnection_secs(5)
        .add_data_client(
            ALPACA,
            AlpacaDataClientFactory,
            AlpacaDataClientConfig(
                api_key="PKfixture",
                api_secret="fixture",
                paper=True,
                instrument_provider=provider,
            ),
        )
        .add_exec_client(
            ALPACA,
            AlpacaExecutionClientFactory,
            AlpacaExecClientConfig(
                api_key="PKfixture",
                api_secret="fixture",
                paper=True,
                instrument_provider=provider,
            ),
        )
        .build()
    )
    node.add_strategy(QuoteSubscriber())

    stop_timing: dict[str, float] = {}

    async def scenario(target: LiveNode) -> None:
        async def trigger_sigterm() -> None:
            for stream in (stock_stream, crypto_stream, trading_stream):
                ok = await asyncio.to_thread(stream.subscribed.wait, 5.0)
                assert ok, "Stream did not subscribe before timeout"
            stop_timing["started"] = time.monotonic()
            os.kill(os.getpid(), signal.SIGTERM)

        trigger = asyncio.create_task(trigger_sigterm())
        await main.run_node(target)
        stop_timing["elapsed"] = time.monotonic() - stop_timing["started"]
        await trigger

    try:
        asyncio.run(scenario(node))
    finally:
        for stream in (stock_stream, crypto_stream, trading_stream):
            stream.release.set()
        node.dispose()
        del node

    captured = capfd.readouterr()
    combined = f"{captured.out}\n{captured.err}"
    assert "disconnect timeout" not in combined
    assert "cleanup is incomplete" not in combined
    assert "Timed out" not in combined
    assert stock_stream.stops == 1
    assert crypto_stream.stops == 1
    assert trading_stream.stops == 1
    assert built_clients["data"]._feeds == {}
    assert built_clients["exec"]._updates is None
    assert stop_timing["elapsed"] >= streams.STOP_TIMEOUT_SECONDS * 0.9
    assert stop_timing["elapsed"] < 4.5
