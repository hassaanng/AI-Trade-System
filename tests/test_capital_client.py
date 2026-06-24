"""
Unit tests for the Capital.com client using mocked HTTP responses. Verifies
parsing logic and the session-expiry-retry behavior WITHOUT needing real
credentials or hitting the real API.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import pytest
from unittest.mock import patch, MagicMock

from app.data_engine.capital_client import (
    CapitalComClient, CapitalComAPIError, CapitalComAuthError, to_epic,
)

MOCK_LOGIN_RESPONSE_BODY = {
    "accountType": "CFD",
    "currentAccountId": "12345678901234567",
    "accounts": [{"accountId": "12345678901234567", "accountName": "USD"}],
}

MOCK_PRICES_RESPONSE = {
    "prices": [
        {
            "snapshotTimeUTC": "2026-06-20T10:00:00",
            "openPrice": {"bid": 1.0848, "ask": 1.0852},
            "highPrice": {"bid": 1.0863, "ask": 1.0867},
            "lowPrice": {"bid": 1.0840, "ask": 1.0844},
            "closePrice": {"bid": 1.0858, "ask": 1.0862},
            "lastTradedVolume": 1523,
        },
        {
            "snapshotTimeUTC": "2026-06-20T11:00:00",
            "openPrice": {"bid": 1.0858, "ask": 1.0862},
            "highPrice": {"bid": 1.0870, "ask": 1.0874},
            "lowPrice": {"bid": 1.0853, "ask": 1.0857},
            "closePrice": {"bid": 1.0867, "ask": 1.0871},
            "lastTradedVolume": 1890,
        },
    ]
}


def _mock_login_resp():
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.headers = {"CST": "fake-cst-token", "X-SECURITY-TOKEN": "fake-security-token"}
    resp.json.return_value = MOCK_LOGIN_RESPONSE_BODY
    return resp


def make_client():
    with patch.object(httpx.Client, "post", return_value=_mock_login_resp()):
        return CapitalComClient(
            api_key="fake-key", identifier="fake@example.com", password="fake-pass",
            base_url="https://demo-api-capital.backend-capital.com",
        )


def test_to_epic_converts_legacy_oanda_style():
    assert to_epic("EUR_USD") == "EURUSD"
    assert to_epic("USD_JPY") == "USDJPY"


def test_to_epic_passes_through_already_correct_format():
    assert to_epic("EURUSD") == "EURUSD"
    assert to_epic("GOLD") == "GOLD"


def test_missing_credentials_raises_clear_error():
    with pytest.raises(CapitalComAPIError, match="credentials missing"):
        CapitalComClient(api_key="", identifier="", password="")


def test_login_failure_raises_auth_error():
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 401
    resp.text = "Invalid credentials"
    with patch.object(httpx.Client, "post", return_value=resp):
        with pytest.raises(CapitalComAuthError):
            CapitalComClient(api_key="bad", identifier="bad@example.com", password="bad")


def test_login_success_stores_session_tokens():
    client = make_client()
    assert client._cst == "fake-cst-token"
    assert client._security_token == "fake-security-token"
    assert client.account_id == "12345678901234567"


def test_get_candles_parses_correctly():
    client = make_client()
    with patch.object(client, "_get", return_value=MOCK_PRICES_RESPONSE):
        df = client.get_candles("EUR_USD", "H1", count=2)

    assert len(df) == 2
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "complete"]
    assert df["timestamp"].is_monotonic_increasing
    # mid price check: open = (1.0848 + 1.0852) / 2 = 1.0850
    assert df.iloc[0]["open"] == pytest.approx(1.0850, abs=1e-6)
    assert df.iloc[0]["close"] == pytest.approx(1.0860, abs=1e-6)
    assert df.iloc[0]["volume"] == 1523
    assert df.iloc[0]["complete"] == True


def test_get_candles_empty_prices_returns_empty_dataframe_with_correct_columns():
    client = make_client()
    with patch.object(client, "_get", return_value={"prices": []}):
        df = client.get_candles("EUR_USD", "H1", count=10)
    assert df.empty
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "complete"]


def test_get_candles_skips_malformed_bars_without_crashing():
    client = make_client()
    malformed_response = {
        "prices": [
            MOCK_PRICES_RESPONSE["prices"][0],
            {"snapshotTimeUTC": "2026-06-20T12:00:00", "openPrice": {}},  # malformed, missing bid/ask
        ]
    }
    with patch.object(client, "_get", return_value=malformed_response):
        df = client.get_candles("EUR_USD", "H1", count=2)
    assert len(df) == 1  # malformed bar skipped, good bar kept


def test_get_candles_uses_epic_naming_in_request_path():
    client = make_client()
    captured = {}

    def fake_get(path, params=None, **kwargs):
        captured["path"] = path
        return {"prices": []}

    with patch.object(client, "_get", side_effect=fake_get):
        client.get_candles("EUR_USD", "H1", count=10)

    assert captured["path"] == "/api/v1/prices/EURUSD"


def test_session_expiry_triggers_relogin_and_retry():
    """
    Core new behavior vs OANDA: a 401 mid-session should trigger exactly one
    re-login, then retry the original request transparently.
    """
    client = make_client()

    expired_resp = MagicMock(spec=httpx.Response)
    expired_resp.status_code = 401

    success_resp = MagicMock(spec=httpx.Response)
    success_resp.status_code = 200
    success_resp.json.return_value = MOCK_PRICES_RESPONSE

    call_sequence = [expired_resp, success_resp]

    with patch.object(client._client, "get", side_effect=call_sequence):
        with patch.object(client, "_login") as mock_login:
            result = client._get("/api/v1/prices/EURUSD", params={"resolution": "HOUR", "max": 10})

    mock_login.assert_called_once()
    assert result == MOCK_PRICES_RESPONSE


def test_get_account_summary_reads_login_time_snapshot():
    """
    get_account_summary() should return the accountInfo captured during
    login — no extra API call needed. This is the realistic shape of
    Capital.com's actual POST /session response body.
    """
    login_resp = MagicMock(spec=httpx.Response)
    login_resp.status_code = 200
    login_resp.headers = {"CST": "fake-cst-token", "X-SECURITY-TOKEN": "fake-security-token"}
    login_resp.json.return_value = {
        "currentAccountId": "12345678901234567",
        "accounts": [{"accountId": "12345678901234567", "accountName": "USD"}],
        "currencyIsoCode": "USD",
        "accountInfo": {"balance": 10000.0, "deposit": 10050.0, "profitLoss": 250.0, "available": 9750.0},
    }

    with patch.object(httpx.Client, "post", return_value=login_resp):
        client = CapitalComClient(
            api_key="fake-key", identifier="fake@example.com", password="fake-pass",
            base_url="https://demo-api-capital.backend-capital.com",
        )

    summary = client.get_account_summary()
    assert summary["balance"] == 10000.0
    assert summary["NAV"] == pytest.approx(10250.0)  # balance + open P&L
    assert summary["currency"] == "USD"


def test_refresh_account_fetches_live_data_via_accounts_endpoint():
    """refresh_account() should make a real call and update the stored
    snapshot, unlike get_account_summary() which is purely local."""
    client = make_client()
    accounts_response = {
        "accounts": [
            {
                "accountId": "12345678901234567",
                "currency": "USD",
                "balance": {"balance": 11000.0, "profitLoss": 100.0, "available": 10900.0},
            }
        ]
    }

    def fake_get(path, params=None, **kwargs):
        if path == "/api/v1/session":
            return {"accountId": "12345678901234567", "currency": "USD"}
        if path == "/api/v1/accounts":
            return accounts_response
        raise AssertionError(f"Unexpected path: {path}")

    with patch.object(client, "_get", side_effect=fake_get):
        summary = client.refresh_account()

    assert summary["balance"] == 11000.0
    assert summary["NAV"] == pytest.approx(11100.0)


def test_redacted_headers_never_leak_real_tokens():
    client = make_client()
    headers = client._auth_headers()
    redacted = client._redacted_headers(headers)
    assert redacted["CST"] == "***REDACTED***"
    assert redacted["X-SECURITY-TOKEN"] == "***REDACTED***"
    assert "fake-cst-token" not in str(redacted)


# ---------- Order execution ----------

CONFIRMED_ACCEPTED_RESPONSE = {
    "date": "2026-06-20T10:00:00.193",
    "status": "OPEN",
    "dealStatus": "ACCEPTED",
    "epic": "EURUSD",
    "dealReference": "o_98c0de50-9cd5-4481-8d81-890c525eeb49",
    "dealId": "006011e7-0001-54c4-0000-000080560043",
    "affectedDeals": [{"dealId": "006011e7-0001-54c4-0000-000080560043", "status": "OPENED"}],
    "level": 1.0852,
    "size": 0.1,
    "direction": "BUY",
    "guaranteedStop": False,
    "trailingStop": False,
}

CONFIRMED_REJECTED_RESPONSE = {
    "dealStatus": "REJECTED",
    "dealReference": "o_rejected-deal",
    "reason": "INSUFFICIENT_FUNDS",
}


def test_place_market_order_sends_correct_payload_and_returns_confirmed_deal():
    client = make_client()
    captured = {}

    def fake_post(path, json_body):
        captured["path"] = path
        captured["body"] = json_body
        return {"dealReference": "o_98c0de50-9cd5-4481-8d81-890c525eeb49"}

    with patch.object(client, "_post", side_effect=fake_post):
        with patch.object(client, "_get", return_value=CONFIRMED_ACCEPTED_RESPONSE):
            result = client.place_market_order(
                "EUR_USD", "BUY", size=0.1, stop_loss_price=1.0800, take_profit_price=1.0950,
            )

    assert captured["path"] == "/api/v1/positions"
    assert captured["body"]["epic"] == "EURUSD"
    assert captured["body"]["direction"] == "BUY"
    assert captured["body"]["size"] == 0.1
    assert captured["body"]["stopLevel"] == 1.0800
    assert captured["body"]["profitLevel"] == 1.0950
    assert result["dealStatus"] == "ACCEPTED"
    assert result["dealId"] == "006011e7-0001-54c4-0000-000080560043"


def test_place_market_order_omits_stop_take_profit_when_not_given():
    client = make_client()
    captured = {}

    def fake_post(path, json_body):
        captured["body"] = json_body
        return {"dealReference": "o_x"}

    with patch.object(client, "_post", side_effect=fake_post):
        with patch.object(client, "_get", return_value=CONFIRMED_ACCEPTED_RESPONSE):
            client.place_market_order("EUR_USD", "BUY", size=0.1)

    assert "stopLevel" not in captured["body"]
    assert "profitLevel" not in captured["body"]


def test_place_market_order_raises_if_no_deal_reference_returned():
    client = make_client()
    with patch.object(client, "_post", return_value={}):  # malformed/empty response
        with pytest.raises(CapitalComAPIError, match="no dealReference"):
            client.place_market_order("EUR_USD", "BUY", size=0.1)


def test_confirm_order_raises_on_rejected_deal():
    """
    Critical safety behavior: Capital.com explicitly documents that a
    successful POST /positions response does NOT guarantee the trade
    opened. confirm_order must surface a rejection as an exception, never
    as a silent success.
    """
    client = make_client()
    with patch.object(client, "_get", return_value=CONFIRMED_REJECTED_RESPONSE):
        with pytest.raises(CapitalComAPIError, match="REJECTED"):
            client.confirm_order("o_rejected-deal")


def test_confirm_order_returns_full_detail_on_acceptance():
    client = make_client()
    with patch.object(client, "_get", return_value=CONFIRMED_ACCEPTED_RESPONSE):
        result = client.confirm_order("o_98c0de50-9cd5-4481-8d81-890c525eeb49")
    assert result["level"] == 1.0852
    assert result["direction"] == "BUY"


def test_get_open_positions_returns_list():
    client = make_client()
    positions_response = {
        "positions": [
            {"position": {"dealId": "abc123", "direction": "BUY", "size": 0.1}, "market": {"epic": "EURUSD"}},
        ]
    }
    with patch.object(client, "_get", return_value=positions_response):
        positions = client.get_open_positions()
    assert len(positions) == 1
    assert positions[0]["position"]["dealId"] == "abc123"


def test_get_open_positions_empty_no_crash():
    client = make_client()
    with patch.object(client, "_get", return_value={"positions": []}):
        positions = client.get_open_positions()
    assert positions == []


def test_close_position_calls_delete_with_deal_id():
    client = make_client()
    captured = {}

    def fake_delete(path):
        captured["path"] = path
        return {"dealReference": "c_close123", "status": "CLOSED"}

    with patch.object(client, "_delete", side_effect=fake_delete):
        result = client.close_position("006011e7-0001-54c4-0000-000080560043")

    assert captured["path"] == "/api/v1/positions/006011e7-0001-54c4-0000-000080560043"
    assert result["status"] == "CLOSED"


def test_place_market_order_full_flow_end_to_end_with_mocked_session():
    """
    End-to-end: login -> place order -> confirm, using only the HTTP-level
    mocks (not mocking _post/_get themselves) so this exercises the actual
    _post and _get retry/auth wiring, not just the higher-level method logic.
    """
    client = make_client()

    post_resp = MagicMock(spec=httpx.Response)
    post_resp.status_code = 200
    post_resp.json.return_value = {"dealReference": "o_98c0de50-9cd5-4481-8d81-890c525eeb49"}

    confirm_resp = MagicMock(spec=httpx.Response)
    confirm_resp.status_code = 200
    confirm_resp.json.return_value = CONFIRMED_ACCEPTED_RESPONSE

    with patch.object(client._client, "post", return_value=post_resp):
        with patch.object(client._client, "get", return_value=confirm_resp):
            result = client.place_market_order(
                "EUR_USD", "BUY", size=0.1, stop_loss_price=1.0800, take_profit_price=1.0950,
            )

    assert result["dealStatus"] == "ACCEPTED"
    assert result["level"] == 1.0852
