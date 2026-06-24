"""
AI News Agent. Per spec: monitors news, analyzes sentiment, warns the
system, adjusts risk. This agent doesn't implement its own news-fetching or
sentiment math — it orchestrates app/news/calendar_client.py and
app/news/sentiment.py into actionable trading guidance.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.news.calendar_client import (
    CalendarClient, EconomicEvent, is_high_importance_event,
    get_upcoming_events, get_recent_events,
)
from app.news.sentiment import CurrencySentiment


@dataclass
class NewsAgentAdvisory:
    timestamp: datetime
    block_new_trades: bool
    risk_multiplier: float  # 1.0 = normal, <1.0 = reduce exposure
    reasons: list = field(default_factory=list)
    upcoming_high_impact_events: list = field(default_factory=list)
    recent_high_impact_events: list = field(default_factory=list)


class NewsAgent:
    def __init__(
        self,
        pre_event_block_minutes: int = 15,
        post_event_caution_minutes: int = 30,
        post_event_risk_multiplier: float = 0.5,
    ):
        self.pre_event_block_minutes = pre_event_block_minutes
        self.post_event_caution_minutes = post_event_caution_minutes
        self.post_event_risk_multiplier = post_event_risk_multiplier
        self._cached_events: list = []
        self._cache_fetched_at: Optional[datetime] = None

    def refresh_calendar(self, calendar_client: Optional[CalendarClient] = None) -> list:
        """Fetches and caches the week's economic calendar. Call this
        periodically (e.g. hourly) rather than on every trade decision — the
        calendar itself doesn't change minute to minute, only the
        time-until-event does."""
        client = calendar_client or CalendarClient()
        try:
            self._cached_events = client.fetch_week_events()
            self._cache_fetched_at = datetime.now(timezone.utc)
        finally:
            if calendar_client is None:
                client.close()
        return self._cached_events

    def get_advisory(
        self,
        relevant_currencies: set,
        now: Optional[datetime] = None,
        sentiment_by_currency: Optional[dict] = None,  # {"USD": CurrencySentiment, ...}
    ) -> NewsAgentAdvisory:
        """
        Returns trading guidance for the given currency pair's relevant
        currencies (e.g. for EUR_USD, pass {"EUR", "USD"}).

        Per spec example: "NFP in 15 minutes -> Block new trades, reduce
        exposure, increase caution."
        """
        now = now or datetime.now(timezone.utc)
        reasons = []
        block_new_trades = False
        risk_multiplier = 1.0

        upcoming = get_upcoming_events(
            self._cached_events, within_minutes=self.pre_event_block_minutes,
            currencies=relevant_currencies, now=now,
        )
        upcoming_high_impact = [e for e in upcoming if is_high_importance_event(e)]

        if upcoming_high_impact:
            block_new_trades = True
            risk_multiplier = 0.0
            for e in upcoming_high_impact:
                minutes_until = (e.event_time - now).total_seconds() / 60
                reasons.append(
                    f"{e.event_name} ({e.currency}) in {minutes_until:.0f} minutes — blocking new trades"
                )

        recent = get_recent_events(
            self._cached_events, within_minutes=self.post_event_caution_minutes,
            currencies=relevant_currencies, now=now,
        )
        recent_high_impact = [e for e in recent if is_high_importance_event(e)]

        if recent_high_impact and not block_new_trades:
            risk_multiplier = min(risk_multiplier, self.post_event_risk_multiplier)
            for e in recent_high_impact:
                minutes_ago = (now - e.event_time).total_seconds() / 60
                reasons.append(
                    f"{e.event_name} ({e.currency}) released {minutes_ago:.0f} minutes ago — "
                    f"reduced exposure during post-release volatility"
                )

        # sentiment-driven caution: strongly conflicting sentiment across the
        # pair's two currencies signals an unusually news-driven, choppier
        # environment than the technical signal alone would suggest
        if sentiment_by_currency:
            for currency in relevant_currencies:
                sentiment: Optional[CurrencySentiment] = sentiment_by_currency.get(currency)
                if sentiment and abs(sentiment.net_sentiment) >= 2.0:
                    direction = "bullish" if sentiment.net_sentiment > 0 else "bearish"
                    reasons.append(
                        f"{currency} showing strong {direction} news sentiment "
                        f"(net {sentiment.net_sentiment:+.2f}) — factor into directional bias"
                    )

        return NewsAgentAdvisory(
            timestamp=now,
            block_new_trades=block_new_trades,
            risk_multiplier=risk_multiplier,
            reasons=reasons,
            upcoming_high_impact_events=upcoming_high_impact,
            recent_high_impact_events=recent_high_impact,
        )
