"""
Tests for the news sentiment engine: lexicon matching, negation handling,
and per-currency aggregation correctness.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone
import pytest

from app.news.sentiment import (
    score_headline, aggregate_currency_sentiment, classify_headline_currency_relevance,
    DEFAULT_CURRENCY_KEYWORDS,
)
from app.news.calendar_client import is_high_importance_event, EconomicEvent, get_upcoming_events, get_recent_events


def test_score_headline_clear_bullish():
    score = score_headline("US Non-Farm Payrolls Beats Expectations, Dollar Surges")
    assert score.bullish_score > 0
    assert score.bearish_score == 0


def test_score_headline_clear_bearish():
    score = score_headline("UK Inflation Misses Expectations as Economy Shows Signs of Recession")
    assert score.bearish_score > 0
    assert score.bullish_score == 0


def test_score_headline_neutral_no_match():
    score = score_headline("Traders await tomorrow's market open")
    assert score.bullish_score == 0
    assert score.bearish_score == 0


def test_score_headline_negation_flips_polarity():
    """'fails to beat expectations' should NOT score as bullish — the
    negation word should flip a bullish term toward bearish."""
    score = score_headline("Jobs Report Fails To Beat Expectations")
    assert score.bearish_score > 0
    assert score.bullish_score == 0 or score.bullish_score < score.bearish_score


def test_score_headline_case_insensitive():
    score_upper = score_headline("DOLLAR SURGES ON HAWKISH FED COMMENTS")
    score_lower = score_headline("dollar surges on hawkish fed comments")
    assert score_upper.bullish_score == score_lower.bullish_score
    assert score_upper.bullish_score > 0


def test_score_headline_multiple_matches_accumulate():
    single = score_headline("Dollar surges")
    double = score_headline("Dollar surges as economy shows robust growth")
    assert double.bullish_score > single.bullish_score


# ---------- Aggregation ----------

def test_aggregate_currency_sentiment_empty_headlines():
    result = aggregate_currency_sentiment("USD", [])
    assert result.headline_count == 0
    assert result.net_sentiment == 0.0


def test_aggregate_currency_sentiment_mixed_headlines():
    headlines = [
        "US Jobs Report Beats Expectations",  # bullish
        "Fed Signals Dovish Stance on Rates",  # bearish
        "Markets Await Tomorrow's Data",       # neutral
    ]
    result = aggregate_currency_sentiment("USD", headlines)
    assert result.headline_count == 3
    assert result.bullish_score > 0
    assert result.bearish_score > 0


def test_aggregate_currency_sentiment_normalizes_by_count():
    """
    Two currencies with identical PER-HEADLINE sentiment intensity but
    different headline volumes should have similar average scores — volume
    alone shouldn't inflate the sentiment magnitude.
    """
    one_headline = ["Dollar surges on strong jobs data"]
    five_headlines = ["Dollar surges on strong jobs data"] * 5

    result_one = aggregate_currency_sentiment("USD", one_headline)
    result_five = aggregate_currency_sentiment("USD", five_headlines)

    assert result_one.bullish_score == pytest.approx(result_five.bullish_score, abs=0.01)


def test_aggregate_currency_sentiment_strongly_bullish_net_positive():
    headlines = ["Dollar surges on hawkish Fed, strong jobs data beats expectations"] * 3
    result = aggregate_currency_sentiment("USD", headlines)
    assert result.net_sentiment > 0


def test_aggregate_currency_sentiment_strongly_bearish_net_negative():
    headlines = ["Dollar plunges as recession fears grow, jobs data misses expectations"] * 3
    result = aggregate_currency_sentiment("USD", headlines)
    assert result.net_sentiment < 0


# ---------- Currency relevance classification ----------

def test_classify_headline_currency_relevance_single_currency():
    relevant = classify_headline_currency_relevance(
        "Federal Reserve Holds Rates Steady", DEFAULT_CURRENCY_KEYWORDS
    )
    assert "USD" in relevant
    assert "EUR" not in relevant


def test_classify_headline_currency_relevance_multiple_currencies():
    relevant = classify_headline_currency_relevance(
        "ECB and Fed Diverge on Rate Policy Outlook", DEFAULT_CURRENCY_KEYWORDS
    )
    assert "USD" in relevant
    assert "EUR" in relevant


def test_classify_headline_currency_relevance_no_match():
    relevant = classify_headline_currency_relevance(
        "Local bakery wins national award", DEFAULT_CURRENCY_KEYWORDS
    )
    assert relevant == []


# ---------- High-importance event detection ----------

def test_is_high_importance_event_by_feed_rating():
    event = EconomicEvent("USD", "Some Minor Report", "HIGH", datetime.now(timezone.utc), None, None, None)
    assert is_high_importance_event(event) is True


def test_is_high_importance_event_by_keyword_override():
    """Even if the feed under-rates it, NFP/CPI/FOMC keywords should force
    high-importance classification."""
    event = EconomicEvent("USD", "Non-Farm Payrolls", "LOW", datetime.now(timezone.utc), None, None, None)
    assert is_high_importance_event(event) is True


def test_is_high_importance_event_false_for_routine_low_impact():
    event = EconomicEvent("AUD", "Building Permits", "LOW", datetime.now(timezone.utc), None, None, None)
    assert is_high_importance_event(event) is False


def test_get_upcoming_events_filters_correctly():
    from datetime import timedelta
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    events = [
        EconomicEvent("USD", "NFP", "HIGH", now + timedelta(minutes=15), None, None, None),
        EconomicEvent("EUR", "ECB Rate Decision", "HIGH", now + timedelta(minutes=90), None, None, None),
        EconomicEvent("USD", "Past Event", "LOW", now - timedelta(minutes=10), None, None, None),
    ]
    upcoming = get_upcoming_events(events, within_minutes=60, now=now)
    assert len(upcoming) == 1
    assert upcoming[0].event_name == "NFP"


def test_get_recent_events_filters_correctly():
    from datetime import timedelta
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    events = [
        EconomicEvent("USD", "Just Released", "HIGH", now - timedelta(minutes=10), None, None, None),
        EconomicEvent("USD", "Old News", "HIGH", now - timedelta(minutes=120), None, None, None),
        EconomicEvent("USD", "Future Event", "HIGH", now + timedelta(minutes=10), None, None, None),
    ]
    recent = get_recent_events(events, within_minutes=30, now=now)
    assert len(recent) == 1
    assert recent[0].event_name == "Just Released"
