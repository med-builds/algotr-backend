from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

ACCOUNT = {
    "status": "ACTIVE",
    "currency": "USD",
    "equity": "101000",
    "last_equity": "100000",
    "cash": "90000.5",
    "buying_power": "400000",
    "trading_blocked": False,
    "account_number": "PAfixture",
}


def test_account_parses_numbers_and_computes_day_pl(client: TestClient, trading: MagicMock) -> None:
    trading.get_account.return_value = ACCOUNT
    assert client.get("/account").json() == {
        "status": "ACTIVE",
        "currency": "USD",
        "equity": 101000.0,
        "last_equity": 100000.0,
        "cash": 90000.5,
        "buying_power": 400000.0,
        "trading_blocked": False,
        "paper": True,
        "paper_verified": True,
        "day_pl": 1000.0,
        "day_pl_pct": 1.0,
    }


def test_day_pl_pct_is_zero_without_prior_equity(client: TestClient, trading: MagicMock) -> None:
    trading.get_account.return_value = {**ACCOUNT, "last_equity": "0"}
    assert client.get("/account").json()["day_pl_pct"] == 0.0


@pytest.mark.parametrize("number", [None, "", "LIVEfixture", "unknown"])
def test_paper_configuration_without_broker_evidence_is_unverified(
    client: TestClient, trading: MagicMock, number: str | None
) -> None:
    trading.get_account.return_value = {**ACCOUNT, "account_number": number}
    body = client.get("/account").json()
    assert body["paper"] is True and body["paper_verified"] is False
    assert "account_number" not in body
