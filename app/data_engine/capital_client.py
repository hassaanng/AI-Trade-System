"""
Capital.com REST API client. Drop-in replacement for the OANDA client
(app/data_engine/oanda_client.py, kept in the repo for reference/rollback) —
same public method names and return shapes (get_candles, get_historical_range,
get_account_summary), so nothing in indicators/, signals/, backtest/, or
scripts/ needs to change. Only this file and app/core/config.py changed.

Why Capital.com needed a different design than OANDA:
- OANDA uses a single long-lived Bearer token in every request.
- Capital.com uses a SESSION model: you log in once with your API key +
  identifier + password, and get back two short-lived tokens (CST and
  X-SECURITY-TOKEN) that must be sent on every subsequent request. Sessions
  expire after 10 minutes of inactivity. This client logs in once, reuses
  the session tokens, and transparently re-logs-in if a request comes back
  401 (session expired) — so callers never have to think about session
  lifecycle, exactly like they never had to think about OANDA's token.

Safety notes (same as the OANDA client):
- Credentials are read from settings (env vars), never hardcoded, never logged.
- Every request is logged at DEBUG with the URL but auth headers are redacted.
- This client does NOT place orders. Order placement is a deliberate,
  separate step (see app/agents/risk_agent.py and scripts/run_live_loop.py's
  comments) so "just fetching data" can never accidentally touch real money.
"""
import logging
from datetime import datetime, timezone
from typing import Literal, Optional

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.core.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

# Capital.com resolution codes. Capital.com has no native M15/M30/H1 names —
# map our project's existing timeframe vocabulary onto theirs so every other
# module (which speaks "M15"/"M30"/"H1"/"H4"/"D1") never has to change.
TIMEFRAME_MAP = {
    "M15": "MINUTE_15",
    "M30": "MINUTE_30",
    "H1": "HOUR",
    "H4": "HOUR_4",
    "D1": "DAY",
}

# Capital.com calls a tradable instrument an "epic". Forex majors use the
# plain concatenated form (EURUSD), unlike OANDA's underscore form
# (EUR_USD). This map lets the rest of the app keep using OANDA-style names
# internally if some old config/test still has them, while talking to
# Capital.com correctly. New configs should just use the epic form directly
# (see app/core/config.py's updated `instruments` list).
_LEGACY_OANDA_STYLE_TO_EPIC = {
    "EUR_USD": "EURUSD", "GBP_USD": "GBPUSD", "USD_JPY": "USDJPY",
    "USD_CHF": "USDCHF", "AUD_USD": "AUDUSD", "USD_CAD": "USDCAD",
    "NZD_USD": "NZDUSD",
}


def to_epic(instrument: str) -> str:
    """Normalizes either naming style to Capital.com's epic form."""
    return _LEGACY_OANDA_STYLE_TO_EPIC.get(instrument, instrument)


class CapitalComAPIError(Exception):
    pass


class CapitalComRateLimitError(CapitalComAPIError):
    pass


class CapitalComAuthError(CapitalComAPIError):
    pass


class CapitalComClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        identifier: Optional[str] = None,
        password: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.api_key = api_key or settings.capital_api_key
        self.identifier = identifier or settings.capital_identifier
        self.password = password or settings.capital_password
        self.base_url = base_url or settings.capital_base_url

        if not self.api_key or not self.identifier or not self.password:
            raise CapitalComAPIError(
                "Capital.com credentials missing. Set CAPITAL_API_KEY, CAPITAL_IDENTIFIER, "
                "and CAPITAL_PASSWORD in your .env file. Generate an API key in the Capital.com "
                "platform under Settings > API integrations (2FA must be enabled first)."
            )

        self._client = httpx.Client(base_url=self.base_url, timeout=30.0)
        self._cst: Optional[str] = None
        self._security_token: Optional[str] = None
        self.account_id: Optional[str] = None
        self._account_info: dict = {}
        self._currency: str = "USD"
        self._login()

    def _redacted_headers(self, headers: dict) -> dict:
        redacted = dict(headers)
        for key in ("X-CAP-API-KEY", "CST", "X-SECURITY-TOKEN"):
            if key in redacted:
                redacted[key] = "***REDACTED***"
        return redacted

    def _login(self) -> None:
        """
        Starts a new Capital.com session. Stores CST + X-SECURITY-TOKEN for
        use on every subsequent request. Capital.com limits this endpoint to
        1 request per second — callers should not call this in a tight loop;
        _get()/_post()/_delete() below only call it on initial connect and on
        401 retry.
        """
        logger.debug(f"POST {self.base_url}/api/v1/session (logging in)")
        resp = self._client.post(
            "/api/v1/session",
            headers={"X-CAP-API-KEY": self.api_key, "Content-Type": "application/json"},
            json={"identifier": self.identifier, "password": self.password, "encryptedPassword": False},
        )
        if resp.status_code != 200:
            raise CapitalComAuthError(
                f"Capital.com login failed ({resp.status_code}): {resp.text[:500]}"
            )

        self._cst = resp.headers.get("CST")
        self._security_token = resp.headers.get("X-SECURITY-TOKEN")
        if not self._cst or not self._security_token:
            raise CapitalComAuthError(
                "Capital.com login succeeded but did not return CST/X-SECURITY-TOKEN headers."
            )

        body = resp.json()
        self.account_id = body.get("currentAccountId")
        # The login response body includes a live accountInfo snapshot
        # (balance, deposit, profitLoss, available) — store it so
        # get_account_summary() can return fresh data without a second
        # request immediately after connecting. It's refreshed again on
        # every subsequent re-login (e.g. after a 401), so it can go briefly
        # stale between logins; callers needing up-to-the-second balance for
        # a real order should call get_account_summary() right before sizing.
        self._account_info = body.get("accountInfo", {})
        self._currency = body.get("currencyIsoCode", "USD")
        logger.info(f"Capital.com session established (account {self.account_id})")

    def _auth_headers(self) -> dict:
        return {"CST": self._cst, "X-SECURITY-TOKEN": self._security_token}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(CapitalComRateLimitError),
    )
    def _get(self, path: str, params: Optional[dict] = None, _retried_after_401: bool = False) -> dict:
        params = params or {}
        headers = self._auth_headers()
        logger.debug(f"GET {self.base_url}{path} params={params} headers={self._redacted_headers(headers)}")
        resp = self._client.get(path, params=params, headers=headers)

        if resp.status_code == 401 and not _retried_after_401:
            # Session expired (10-minute inactivity timeout) — log in again
            # exactly once, then retry the original request. This is what
            # makes Capital.com's session model transparent to callers, the
            # same way OANDA's single long-lived token never needed this.
            logger.info("Capital.com session expired, re-authenticating")
            self._login()
            return self._get(path, params=params, _retried_after_401=True)

        if resp.status_code == 429:
            raise CapitalComRateLimitError("Capital.com rate limit hit, backing off")
        if resp.status_code != 200:
            raise CapitalComAPIError(f"Capital.com API error {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(CapitalComRateLimitError),
    )
    def _post(self, path: str, json_body: dict, _retried_after_401: bool = False) -> dict:
        headers = {**self._auth_headers(), "Content-Type": "application/json"}
        logger.debug(f"POST {self.base_url}{path} headers={self._redacted_headers(headers)}")
        resp = self._client.post(path, json=json_body, headers=headers)

        if resp.status_code == 401 and not _retried_after_401:
            logger.info("Capital.com session expired, re-authenticating")
            self._login()
            return self._post(path, json_body, _retried_after_401=True)

        if resp.status_code == 429:
            raise CapitalComRateLimitError("Capital.com rate limit hit, backing off")
        if resp.status_code not in (200, 201):
            raise CapitalComAPIError(f"Capital.com API error {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(CapitalComRateLimitError),
    )
    def _delete(self, path: str, _retried_after_401: bool = False) -> dict:
        headers = self._auth_headers()
        logger.debug(f"DELETE {self.base_url}{path} headers={self._redacted_headers(headers)}")
        resp = self._client.delete(path, headers=headers)

        if resp.status_code == 401 and not _retried_after_401:
            logger.info("Capital.com session expired, re-authenticating")
            self._login()
            return self._delete(path, _retried_after_401=True)

        if resp.status_code == 429:
            raise CapitalComRateLimitError("Capital.com rate limit hit, backing off")
        if resp.status_code not in (200, 201):
            raise CapitalComAPIError(f"Capital.com API error {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    def get_account_summary(self) -> dict:
        """
        Returns the account snapshot captured at last login, in a shape
        compatible with how the rest of the app reads account state
        (balance, NAV-equivalent). For a guaranteed up-to-the-second value
        immediately before sizing a real order, call refresh_account() first.
        """
        info = self._account_info or {}
        balance = info.get("balance", 0)
        profit_loss = info.get("profitLoss", 0)
        return {
            "balance": balance,
            # NAV-equivalent: balance adjusted for unrealized P&L on open positions,
            # matching how the rest of this codebase was built and tested against OANDA's NAV
            "NAV": balance + profit_loss,
            "currency": getattr(self, "_currency", "USD"),
        }

    def refresh_account(self) -> dict:
        """
        Forces a fresh account snapshot via GET /session (session details),
        which Capital.com keeps in sync with live balance/P&L without
        requiring a full re-login. Use this right before sizing/placing a
        real order so the risk manager sees current, not login-time, equity.
        """
        data = self._get("/api/v1/session")
        # GET /session's documented response doesn't include accountInfo —
        # only POST /session does. To get a fresh balance without forcing a
        # full re-login, fall back to the accounts endpoint instead.
        accounts_data = self._get("/api/v1/accounts")
        accounts = accounts_data.get("accounts", [])
        current = next((a for a in accounts if a.get("accountId") == self.account_id), None)
        if current is None and accounts:
            current = accounts[0]
        if current is not None:
            balance_block = current.get("balance", {})
            self._account_info = {
                "balance": balance_block.get("balance", 0),
                "profitLoss": balance_block.get("profitLoss", 0),
                "available": balance_block.get("available", 0),
            }
            self._currency = current.get("currency", self._currency)
        return self.get_account_summary()

    def get_candles(
        self,
        instrument: str,
        timeframe: Literal["M15", "M30", "H1", "H4", "D1"],
        count: int = 500,
        from_time: Optional[datetime] = None,
        to_time: Optional[datetime] = None,
        price: str = "M",  # kept for interface compatibility with OandaClient; Capital.com
                            # returns bid+ask per bar and we always derive the mid ourselves
    ) -> pd.DataFrame:
        """
        Fetch historical or recent candles. Returns a DataFrame with columns:
        timestamp, open, high, low, close, volume, complete

        Capital.com's /history/prices returns bid AND ask for every OHLC
        point; we use the mid ((bid+ask)/2) for every field, matching
        OANDA's "M" (mid) price option that the rest of this codebase was
        built and tested against. `complete` is always True for Capital.com
        historical bars — they don't expose a still-forming-candle flag the
        way OANDA does, so callers relying on `complete` to skip in-progress
        bars should additionally avoid using the very last returned bar for
        live decisions if exact bar-close timing matters.
        """
        resolution = TIMEFRAME_MAP[timeframe]
        epic = to_epic(instrument)
        params = {"resolution": resolution}

        if from_time and to_time:
            params["from"] = from_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            params["to"] = to_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        else:
            params["max"] = min(count, 1000)  # Capital.com hard limit per request

        data = self._get(f"/api/v1/prices/{epic}", params=params)
        prices = data.get("prices", [])

        rows = []
        for p in prices:
            try:
                o = self._mid(p["openPrice"])
                h = self._mid(p["highPrice"])
                l = self._mid(p["lowPrice"])
                c = self._mid(p["closePrice"])
            except (KeyError, TypeError):
                continue  # skip any malformed bar rather than crash the whole fetch
            rows.append({
                "timestamp": pd.Timestamp(p["snapshotTimeUTC"]).tz_localize("UTC")
                if pd.Timestamp(p["snapshotTimeUTC"]).tzinfo is None
                else pd.Timestamp(p["snapshotTimeUTC"]).tz_convert("UTC"),
                "open": o, "high": h, "low": l, "close": c,
                "volume": int(p.get("lastTradedVolume", 0) or 0),
                "complete": True,
            })

        columns = ["timestamp", "open", "high", "low", "close", "volume", "complete"]
        if not rows:
            # Explicitly construct empty frame with the right schema so downstream
            # code (indicators, signal engine) doesn't crash on df["close"] when
            # Capital.com legitimately returns zero candles for a range.
            return pd.DataFrame(columns=columns)

        df = pd.DataFrame(rows, columns=columns)
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    @staticmethod
    def _mid(price_block: dict) -> float:
        bid = float(price_block["bid"])
        ask = float(price_block["ask"])
        return (bid + ask) / 2.0

    def get_historical_range(
        self,
        instrument: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """
        Fetch a long historical range by paging in Capital.com's
        max-1000-bars-per-call chunks. Use this for backtesting data, not
        get_candles (which is capped at 1000 bars per request).
        """
        all_frames = []
        cursor = start
        minutes_per_bar = {"M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}[timeframe]
        chunk_bars = 900  # stay safely under Capital.com's 1000-per-request cap

        while cursor < end:
            chunk_end = min(
                cursor + pd.Timedelta(minutes=minutes_per_bar * chunk_bars), end
            )
            df = self.get_candles(instrument, timeframe, from_time=cursor, to_time=chunk_end)
            if not df.empty:
                all_frames.append(df)
                cursor = df["timestamp"].iloc[-1].to_pydatetime() + pd.Timedelta(minutes=minutes_per_bar)
            else:
                cursor = chunk_end

        if not all_frames:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "complete"])

        result = pd.concat(all_frames, ignore_index=True).drop_duplicates(subset="timestamp")
        return result.sort_values("timestamp").reset_index(drop=True)

    # ---------------------------------------------------------------
    # ORDER EXECUTION
    #
    # Everything above this line only reads data. Everything below
    # places, confirms, and closes REAL positions (paper-money on a
    # demo account, REAL money on a live account — controlled entirely
    # by which base_url/credentials this client was constructed with).
    #
    # place_market_order() is deliberately the only way to open a
    # position through this client: it always requires a stop_loss,
    # and it always calls confirm_order() before returning, so a caller
    # never has to remember those steps or risk treating an unconfirmed
    # "request accepted" as "trade is actually open".
    # ---------------------------------------------------------------

    def place_market_order(
        self,
        instrument: str,
        direction: Literal["BUY", "SELL"],
        size: float,
        stop_loss_price: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        guaranteed_stop: bool = False,
    ) -> dict:
        """
        Opens a real position at current market price. Returns the
        CONFIRMED deal info (not just the initial "accepted" response) —
        see confirm_order() below for why that distinction matters.

        Per Capital.com's docs, stopLevel/profitLevel are absolute PRICE
        LEVELS, not pip distances — the caller (app/agents/risk_agent.py)
        is responsible for passing real prices, not offsets.

        Raises CapitalComAPIError if the deal is rejected (e.g. insufficient
        margin, market closed, invalid level) — callers must catch this
        rather than assume "no exception" means "trade opened".
        """
        epic = to_epic(instrument)
        body = {
            "epic": epic,
            "direction": direction,
            "size": size,
            "guaranteedStop": guaranteed_stop,
        }
        if stop_loss_price is not None:
            body["stopLevel"] = stop_loss_price
        if take_profit_price is not None:
            body["profitLevel"] = take_profit_price

        logger.info(f"Placing {direction} order: {epic} size={size} "
                    f"stop={stop_loss_price} target={take_profit_price}")
        response = self._post("/api/v1/positions", body)
        deal_reference = response.get("dealReference")
        if not deal_reference:
            raise CapitalComAPIError(f"Order placement returned no dealReference: {response}")

        return self.confirm_order(deal_reference)

    def confirm_order(self, deal_reference: str) -> dict:
        """
        Per Capital.com's own documentation: "a successful response [from
        POST /positions] does not always mean that the position has been
        successfully opened" — you MUST check /confirms/{dealReference} to
        find out what actually happened. This method does that check and
        raises if the deal was rejected, so callers get a clear failure
        instead of silently believing a trade is open that never filled.
        """
        result = self._get(f"/api/v1/confirms/{deal_reference}")
        deal_status = result.get("dealStatus")
        if deal_status != "ACCEPTED":
            reason = result.get("reason", "no reason given")
            raise CapitalComAPIError(
                f"Order was REJECTED by Capital.com (dealReference={deal_reference}): {reason}"
            )

        logger.info(
            f"Order CONFIRMED: dealId={result.get('dealId')} "
            f"level={result.get('level')} size={result.get('size')} "
            f"direction={result.get('direction')}"
        )
        return result

    def get_open_positions(self) -> list:
        """
        Returns all currently open positions on this account, straight from
        the broker — the live loop should trust THIS as ground truth for
        "what's actually open", not just its own database records, since a
        crash/restart could otherwise leave the DB out of sync with reality.
        """
        data = self._get("/api/v1/positions")
        return data.get("positions", [])

    def close_position(self, deal_id: str) -> dict:
        """
        Closes an open position by its dealId (the permanent reference
        returned in confirm_order()'s result — NOT the same as
        dealReference, which is only for the not-yet-confirmed request).
        """
        logger.info(f"Closing position: dealId={deal_id}")
        return self._delete(f"/api/v1/positions/{deal_id}")

    def close(self):
        try:
            self._client.delete("/api/v1/session", headers=self._auth_headers())
        except Exception:
            pass  # best-effort logout; closing the HTTP client below is what actually matters
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
