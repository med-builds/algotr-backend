import asyncio
import logging
import os
import signal
import socket
from contextlib import suppress
from types import FrameType
from typing import cast

import redis
import truststore
from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.models import Order, Position, TradeAccount
from alpaca.trading.requests import GetOrdersRequest
from nautilus_trader.live import LiveNode
from nautilus_trader.model import InstrumentId

from app.core.database import engine
from app.core.settings import Settings, get_settings
from trading_node import metrics
from trading_node.alpaca_adapter.parsing import instrument_id_of, normalize_symbol
from trading_node.credentials import ModeMismatchError, check_mode
from trading_node.factory import deployed, load
from trading_node.state_writer import StateWriter

logger = logging.getLogger(__name__)


def known_instruments(trading: TradingClient) -> set[InstrumentId]:
    """What the account holds or has working: reconciliation must be able to price all of it."""
    positions = cast(list[Position], trading.get_all_positions())
    orders = cast(list[Order], trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN)))
    held = {normalize_symbol(p.symbol, p.asset_class) for p in positions}
    working = {normalize_symbol(o.symbol or "", o.asset_class) for o in orders if o.asset_class}
    return {instrument_id_of(symbol) for symbol in held | working}


def validate(settings: Settings) -> None:
    """The safe default: load the factory and say what it would deploy, never touch a venue."""
    load(settings.node_factory)
    for item in deployed(engine()):
        logger.info(
            "Would run %s (%s, version %s) at %.1f%% of the account",
            item.name,
            item.stage,
            item.version_id,
            item.allocation * 100,
        )
    logger.info("NODE_MODE=validate: nothing connects or trades; set NODE_MODE=live to run")


async def run_node(node: LiveNode) -> None:
    """Run `node` on the event loop until stopped by SIGTERM or SIGINT."""
    handle = node.handle()
    loop = asyncio.get_running_loop()
    stopping = False
    registered: list[signal.Signals] = []
    previous: dict[signal.Signals, object] = {}

    def request_stop(sig_name: str) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        logger.info("Received %s; stopping trading node...", sig_name)
        handle.stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, request_stop, sig.name)
            registered.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            with suppress(OSError, RuntimeError, ValueError):
                previous[sig] = signal.getsignal(sig)

                def on_signal(_signum: int, _frame: FrameType | None, name: str = sig.name) -> None:
                    loop.call_soon_threadsafe(request_stop, name)

                signal.signal(sig, on_signal)

    try:
        await node.run_async()
    finally:
        for sig in registered:
            with suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)
        for sig, handler in previous.items():
            with suppress(OSError, RuntimeError, ValueError, TypeError):
                signal.signal(sig, handler)  # type: ignore[arg-type]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    truststore.inject_into_ssl()
    settings = get_settings()
    if settings.node_mode != "live":
        validate(settings)
        return
    trading = TradingClient(
        settings.alpaca_api_key, settings.alpaca_api_secret, paper=settings.alpaca_paper
    )
    try:
        account = cast(TradeAccount, trading.get_account())
        mode, key = settings.alpaca_trading_mode, settings.alpaca_api_key
        check_mode(mode, settings.alpaca_paper, key, account)
    except (APIError, ModeMismatchError) as exc:
        logger.error("The trading node will not start: %s", exc)
        raise SystemExit(2) from exc
    metrics.serve(settings.node_metrics_port)
    name = f"{socket.gethostname()}-{os.getpid()}"
    redis_client = (
        redis.Redis.from_url(settings.redis_url, socket_timeout=2)
        if settings.event_transport == "redis_streams"
        else None
    )
    writer = StateWriter(engine(), redis_client=redis_client)
    writer.start()
    node: LiveNode | None = None
    try:
        writer.status(
            "node",
            {"state": "starting", "node": name, "mode": settings.alpaca_trading_mode},
            announce=True,
        )
        streamed = [instrument_id_of(symbol) for symbol in settings.stream_symbols]
        instruments = known_instruments(trading) | set(streamed)
        factory = load(settings.node_factory)
        node = cast(
            LiveNode, factory(settings, engine(), writer, name, sorted(instruments, key=str))
        )
        asyncio.run(run_node(node))
    finally:
        try:
            if node is not None:
                node.dispose()
        finally:
            try:
                writer.status("node", {"state": "stopped", "node": name}, announce=True)
                writer.flush()
            finally:
                writer.stop()


if __name__ == "__main__":
    main()
