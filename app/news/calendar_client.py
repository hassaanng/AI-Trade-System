"""
Economic calendar client. Pulls scheduled high-impact news events (NFP, CPI,
FOMC, etc.) from ForexFactory's public JSON feed — no API key required.

Design note: this is read-only market context, not a trading decision by
itself. The AI News Agent (app/agents/news_agent.py) consumes this to decide
whether to block/throttle trading around event times.
"""
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Literal, Optional
import httpx
import pandas as pd

from app.core.config import get_settings

Impact = Literal["LOW", "MEDIUM", "HIGH"]

FF_IMPACT_MAP = {
    "Low": "LOW", "Medium": "MEDIUM", "High": "HIGH",
    "Holiday": "LOW", "Non-Economic": "LOW",
}

# Currencies the spec explicitly tracks
TRACKED_CURRENCIES = {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"}

HIGH_IMPORTANCE_EVENT_KEYWORDS = [
    "non-farm", "nfp", "cpi", "interest rate", "fomc", "gdp",
    "rate decision", "employment", "unemployment", "ecb", "boe", "boj", "rba", "boc",
]


@dataclass
class EconomicEvent:
    currency: str
    event_name: str
    impact: Impact
    event_time: datetime
    forecast: Optional[str]
    previous: Optional[str]
    actual: Optional[str]
    source: str = "forexfactory"


class CalendarClient:
    def __init__(self, calendar_url: Optional[str] = None):
        settings = get_settings()
        self.calendar_url = calendar_url or settings.forexfactory_calendar_url
        self._client = httpx.Client(timeout=20.0)

    def fetch_week_events(self) -> list:
        """
        Fetches this week's calendar. Returns list[EconomicEvent], filtered
        to TRACKED_CURRENCIES only (the spec's explicit currency list).
        Raises on network failure rather than silently returning an empty
        list — callers (the news agent) need to know if calendar data is
        stale/unavailable so they don't trade blind to upcoming events.
        """
        resp = self._client.get(self.calendar_url)
        resp.raise_for_status()
        raw_events = resp.json()

        events = []
        for e in raw_events:
            currency = e.get("country", "").upper()
            if currency not in TRACKED_CURRENCIES:
                continue

            try:
                event_time = pd.Timestamp(e["date"]).to_pydatetime()
                if event_time.tzinfo is None:
                    event_time = event_time.replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue

            impact = FF_IMPACT_MAP.get(e.get("impact", ""), "LOW")

            events.append(EconomicEvent(
                currency=currency,
                event_name=e.get("title", "Unknown Event"),
                impact=impact,
                event_time=event_time,
                forecast=e.get("forecast") or None,
                previous=e.get("previous") or None,
                actual=e.get("actual") or None,
            ))

        return sorted(events, key=lambda ev: ev.event_time)

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def is_high_importance_event(event: EconomicEvent) -> bool:
    """
    Cross-checks BOTH the feed's own impact rating AND a keyword match against
    the spec's explicit list (CPI/NFP/FOMC/rates/GDP/ECB/BOE/BOJ), since
    different calendar feeds rate importance inconsistently — a keyword hit
    is treated as high importance even if the feed itself under-rates it.
    """
    if event.impact == "HIGH":
        return True
    name_lower = event.event_name.lower()
    return any(keyword in name_lower for keyword in HIGH_IMPORTANCE_EVENT_KEYWORDS)


def get_upcoming_events(
    events: list, within_minutes: int = 60, currencies: Optional[set] = None,
    now: Optional[datetime] = None,
) -> list:
    """Filter events to those occurring within the next `within_minutes`,
    optionally restricted to specific currencies."""
    now = now or datetime.now(timezone.utc)
    cutoff = now + timedelta(minutes=within_minutes)

    filtered = [e for e in events if now <= e.event_time <= cutoff]
    if currencies:
        filtered = [e for e in filtered if e.currency in currencies]
    return filtered


def get_recent_events(
    events: list, within_minutes: int = 30, currencies: Optional[set] = None,
    now: Optional[datetime] = None,
) -> list:
    """Filter events that JUST occurred (e.g. for post-release volatility
    caution), within the last `within_minutes`."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=within_minutes)

    filtered = [e for e in events if cutoff <= e.event_time <= now]
    if currencies:
        filtered = [e for e in filtered if e.currency in currencies]
    return filtered
