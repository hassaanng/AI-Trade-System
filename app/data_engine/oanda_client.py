"""
OANDA REST API client. Handles auth, candle fetching, and account info.

Safety notes:
- The token is read from settings (env var), never hardcoded, never logged.
- Every request is logged at DEBUG with the URL but the Authorization header
  is redacted — see `_redacted_headers`.
- This client does NOT place orders. Order placement lives in
  app/risk/execution.py behind explicit live-trading safety checks, by design,
  so "just fetching data" can never accidentally touch real money.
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

# OANDA granularity codes
TIMEFRAME_MAP = {
    "M15": "M15",
    "M30": "M30",
    "H1": "H1",
    "H4": "H4",
    "D1": "D",
}


class OandaAPIError(Exception):
    pass


class OandaRateLimitError(OandaAPIError):
    pass


class OandaClient:
    def __init__(self, token: Optional[str] = None, account_id: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.token = token or settings.oanda_api_token
        self.account_id = account_id or settings.oanda_account_id
        self.base_url = base_url or settings.oanda_base_url

        if not self.token:
            raise OandaAPIError(
                "No OANDA API token configured. Set OANDA_API_TOKEN in your .env file. "
                "Get a practice token at https://www.oanda.com/demo-account/tpa/personal_token"
            )

        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            timeout=30.0,
        )

    def _redacted_headers(self) -> dict:
        return {"Authorization": "Bearer ***REDACTED***", "Content-Type": "application/json"}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(OandaRateLimitError),
    )
    def _get(self, path: str, params: dict) -> dict:
        logger.debug(f"GET {self.base_url}{path} params={params} headers={self._redacted_headers()}")
        resp = self._client.get(path, params=params)
        if resp.status_code == 429:
            raise OandaRateLimitError("OANDA rate limit hit, backing off")
        if resp.status_code != 200:
            raise OandaAPIError(f"OANDA API error {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    def get_account_summary(self) -> dict:
        """Sanity-check call: confirms token + account_id are valid."""
        data = self._get(f"/v3/accounts/{self.account_id}/summary", params={})
        return data.get("account", {})

    def get_candles(
        self,
        instrument: str,
        timeframe: Literal["M15", "M30", "H1", "H4", "D1"],
        count: int = 500,
        from_time: Optional[datetime] = None,
        to_time: Optional[datetime] = None,
        price: str = "M",  # M=mid, B=bid, A=ask
    ) -> pd.DataFrame:
        """
        Fetch historical or recent candles. Returns a DataFrame with columns:
        timestamp, open, high, low, close, volume, complete

        If from_time/to_time given, count is ignored (OANDA rule: can't mix count with both).
        """
        granularity = TIMEFRAME_MAP[timeframe]
        params = {"granularity": granularity, "price": price}

        if from_time and to_time:
            params["from"] = from_time.astimezone(timezone.utc).isoformat()
            params["to"] = to_time.astimezone(timezone.utc).isoformat()
        else:
            params["count"] = min(count, 5000)  # OANDA hard limit per request

        data = self._get(f"/v3/instruments/{instrument}/candles", params=params)
        candles = data.get("candles", [])

        rows = []
        price_key = {"M": "mid", "B": "bid", "A": "ask"}[price]
        for c in candles:
            p = c[price_key]
            rows.append({
                "timestamp": pd.Timestamp(c["time"]).tz_convert("UTC"),
                "open": float(p["o"]),
                "high": float(p["h"]),
                "low": float(p["l"]),
                "close": float(p["c"]),
                "volume": int(c["volume"]),
                "complete": bool(c["complete"]),
            })

        columns = ["timestamp", "open", "high", "low", "close", "volume", "complete"]
        if not rows:
            # Explicitly construct empty frame with the right schema so downstream
            # code (indicators, signal engine) doesn't crash on df["close"] when
            # OANDA legitimately returns zero candles for a range.
            return pd.DataFrame(columns=columns)

        df = pd.DataFrame(rows, columns=columns)
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def get_historical_range(
        self,
        instrument: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """
        Fetch a long historical range by paging in OANDA's max-5000-candles-per-call
        chunks. Use this for backtesting data, not get_candles (which is capped).
        """
        all_frames = []
        cursor = start
        # rough bar duration per timeframe, used to estimate chunk size
        minutes_per_bar = {"M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}[timeframe]
        chunk_bars = 4500  # stay safely under the 5000 cap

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

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
