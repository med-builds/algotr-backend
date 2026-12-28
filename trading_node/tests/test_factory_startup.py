"""Native node construction and cleanup, without connecting to any broker."""

import gc
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from alpaca.trading.client import TradingClient
from nautilus_trader.model import InstrumentId
from sqlalchemy.engine import Engine

from app.core.settings import Settings
from trading_node import factory
from trading_node.state_writer import StateWriter

SETTINGS = Settings(alpaca_api_key="PKfixture", alpaca_api_secret="fixture", alpaca_paper=True)
BTC = InstrumentId.from_str("BTC/USD.ALPACA")


@pytest.fixture(autouse=True)
def collect_cycles() -> Iterator[None]:
    yield
    gc.collect()


def test_factory_builds_and_disposes_native_node(
    database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden = MagicMock(side_effect=AssertionError("Broker access forbidden"))
    monkeypatch.setattr(TradingClient, "get_account", forbidden)
    monkeypatch.setattr(TradingClient, "submit_order", forbidden)
    writer = StateWriter(database)
    for _ in range(2):
        node = factory.build(SETTINGS, database, writer, "fixture", [BTC])
        try:
            assert not node.is_running
            assert str(node.trader_id) == "ALGOTR-001"
        finally:
            node.dispose()
            del node
            gc.collect()
    forbidden.assert_not_called()


def test_failed_platform_registration_releases_native_node(
    database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = StateWriter(database)

    def fail(*args: object) -> None:
        raise RuntimeError("fixture")

    with monkeypatch.context() as scoped:
        scoped.setattr(factory, "add_platform", fail)
        with pytest.raises(RuntimeError, match="fixture"):
            factory.build(SETTINGS, database, writer, "fixture", [BTC])
    gc.collect()
    node = factory.build(SETTINGS, database, writer, "fixture", [BTC])
    node.dispose()
    del node
