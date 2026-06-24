"""
Tests for the AI agents: News, Market Analyst, Risk Manager, Learning.
Focused on the spec's explicit behavioral examples (NFP blocking trades,
condition win-rate thresholds driving retraining/avoidance recommendations).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import pytest

from app.agents.news_agent import NewsAgent
from app.agents.market_analyst_agent import MarketAnalystAgent
from app.agents.risk_agent import RiskManagerAgent
from app.agents.learning_agent import LearningAgent
from app.news.calendar_client import EconomicEvent
from app.news.sentiment import CurrencySentiment
from app.risk.manager import AccountState, RiskLimits
from app.regime.adaptive_strategy import get_strategy_adjustment
from app.indicators.aggregator import compute_all_indicators


def make_trend_df(n=300, seed=1, direction=1):
    rng = np.random.default_rng(seed)
    close = 1.1000 + np.cumsum(np.full(n, direction * 0.0003) + rng.normal(0, 0.0002, n))
    high = close + np.abs(rng.normal(0, 0.0002, n))
    low = close - np.abs(rng.normal(0, 0.0002, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.integers(500, 2000, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return compute_all_indicators(df)


# ---------- News Agent ----------

def test_news_agent_blocks_trades_before_nfp():
    """Direct test of the spec's example: 'NFP in 15 minutes -> block new trades'."""
    agent = NewsAgent(pre_event_block_minutes=15)
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    agent._cached_events = [
        EconomicEvent("USD", "Non-Farm Payrolls", "HIGH", now + timedelta(minutes=10), None, None, None),
    ]
    advisory = agent.get_advisory(relevant_currencies={"USD", "EUR"}, now=now)
    assert advisory.block_new_trades is True
    assert advisory.risk_multiplier == 0.0
    assert len(advisory.upcoming_high_impact_events) == 1


def test_news_agent_does_not_block_far_future_events():
    agent = NewsAgent(pre_event_block_minutes=15)
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    agent._cached_events = [
        EconomicEvent("USD", "Non-Farm Payrolls", "HIGH", now + timedelta(hours=5), None, None, None),
    ]
    advisory = agent.get_advisory(relevant_currencies={"USD"}, now=now)
    assert advisory.block_new_trades is False


def test_news_agent_reduces_risk_after_recent_high_impact_event():
    agent = NewsAgent(post_event_caution_minutes=30, post_event_risk_multiplier=0.5)
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    agent._cached_events = [
        EconomicEvent("USD", "FOMC Rate Decision", "HIGH", now - timedelta(minutes=10), None, None, None),
    ]
    advisory = agent.get_advisory(relevant_currencies={"USD"}, now=now)
    assert advisory.block_new_trades is False
    assert advisory.risk_multiplier == 0.5


def test_news_agent_ignores_irrelevant_currency_events():
    agent = NewsAgent(pre_event_block_minutes=15)
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    agent._cached_events = [
        EconomicEvent("JPY", "BOJ Rate Decision", "HIGH", now + timedelta(minutes=5), None, None, None),
    ]
    advisory = agent.get_advisory(relevant_currencies={"USD", "EUR"}, now=now)
    assert advisory.block_new_trades is False


def test_news_agent_surfaces_strong_sentiment():
    agent = NewsAgent()
    agent._cached_events = []
    now = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)
    sentiment = {"USD": CurrencySentiment("USD", now, 3.0, 0.5, 2.5, 5, [])}
    advisory = agent.get_advisory(relevant_currencies={"USD"}, now=now, sentiment_by_currency=sentiment)
    assert any("bullish" in r for r in advisory.reasons)


# ---------- Market Analyst Agent ----------

def test_market_analyst_agent_produces_full_analysis():
    agent = MarketAnalystAgent(primary_timeframe="H1")
    df = make_trend_df(seed=10, direction=1)
    timeframe_dfs = {"M15": df, "M30": df, "H1": df}

    analysis = agent.analyze("EUR_USD", timeframe_dfs, require_mtf_agreement=False)

    assert analysis.instrument == "EUR_USD"
    assert analysis.regime is not None
    assert analysis.signal is not None
    assert isinstance(analysis.summary, str) and len(analysis.summary) > 0


def test_market_analyst_agent_raises_on_missing_primary_timeframe_data():
    agent = MarketAnalystAgent(primary_timeframe="H1")
    with pytest.raises(ValueError):
        agent.analyze("EUR_USD", {"H1": pd.DataFrame()})


def test_market_analyst_summary_mentions_regime_and_signal():
    agent = MarketAnalystAgent(primary_timeframe="H1")
    df = make_trend_df(seed=20, direction=1)
    timeframe_dfs = {"M15": df, "M30": df, "H1": df}
    analysis = agent.analyze("EUR_USD", timeframe_dfs, require_mtf_agreement=False)
    assert analysis.regime.regime in analysis.summary
    assert "Signal" in analysis.summary


# ---------- Risk Manager Agent ----------

def test_risk_agent_blocks_when_news_says_block():
    from app.agents.news_agent import NewsAgentAdvisory
    risk_agent = RiskManagerAgent()
    account = AccountState(balance=10000, equity=10000)
    adjustment = get_strategy_adjustment("UPTREND", volatility_percentile=50)
    advisory = NewsAgentAdvisory(
        timestamp=datetime.now(timezone.utc), block_new_trades=True, risk_multiplier=0.0,
        reasons=["NFP imminent"],
    )
    decision = risk_agent.decide(
        account, "EUR_USD", entry_price=1.1000, atr=0.0020, direction="BUY",
        strategy_adjustment=adjustment, news_advisory=advisory,
    )
    assert decision.blocked_by_news is True
    assert decision.approval.approved is False


def test_risk_agent_approves_normal_trade_without_news_block():
    risk_agent = RiskManagerAgent()
    account = AccountState(balance=10000, equity=10000)
    adjustment = get_strategy_adjustment("UPTREND", volatility_percentile=50)
    decision = risk_agent.decide(
        account, "EUR_USD", entry_price=1.1000, atr=0.0020, direction="BUY",
        strategy_adjustment=adjustment, news_advisory=None,
    )
    assert decision.blocked_by_news is False
    assert decision.approval.approved is True
    assert decision.approval.lot_size > 0


def test_risk_agent_reduces_size_in_ranging_regime_vs_strong_trend():
    risk_agent = RiskManagerAgent(risk_manager=__import__(
        "app.risk.manager", fromlist=["RiskManager"]
    ).RiskManager(RiskLimits(max_risk_per_trade_pct=1.0, min_risk_reward_ratio=0.5)))
    account = AccountState(balance=10000, equity=10000)

    strong_trend_adj = get_strategy_adjustment("STRONG_UPTREND", volatility_percentile=50)
    ranging_adj = get_strategy_adjustment("RANGING", volatility_percentile=50)

    decision_strong = risk_agent.decide(account, "EUR_USD", 1.1000, 0.0020, "BUY", strong_trend_adj)
    decision_ranging = risk_agent.decide(account, "EUR_USD", 1.1000, 0.0020, "BUY", ranging_adj)

    assert decision_ranging.approval.risk_pct <= decision_strong.approval.risk_pct


def test_risk_agent_decision_exposes_stop_and_take_profit_prices():
    """
    Critical for actual order placement: the live loop needs the real
    stop/take levels the risk manager computed, not just lot_size — without
    this, there's no way to tell the broker where to place protective
    orders alongside the entry.
    """
    risk_agent = RiskManagerAgent()
    account = AccountState(balance=10000, equity=10000)
    adjustment = get_strategy_adjustment("UPTREND", volatility_percentile=50)
    decision = risk_agent.decide(
        account, "EUR_USD", entry_price=1.1000, atr=0.0020, direction="BUY",
        strategy_adjustment=adjustment,
    )
    assert decision.stop_loss_price is not None
    assert decision.take_profit_price is not None
    assert decision.stop_loss_price < 1.1000  # BUY stop must be below entry
    assert decision.take_profit_price > 1.1000  # BUY target must be above entry


def test_risk_agent_decision_stop_take_levels_none_when_blocked_by_news():
    from app.agents.news_agent import NewsAgentAdvisory
    risk_agent = RiskManagerAgent()
    account = AccountState(balance=10000, equity=10000)
    adjustment = get_strategy_adjustment("UPTREND", volatility_percentile=50)
    advisory = NewsAgentAdvisory(
        timestamp=datetime.now(timezone.utc), block_new_trades=True, risk_multiplier=0.0,
        reasons=["NFP imminent"],
    )
    decision = risk_agent.decide(
        account, "EUR_USD", entry_price=1.1000, atr=0.0020, direction="BUY",
        strategy_adjustment=adjustment, news_advisory=advisory,
    )
    assert decision.stop_loss_price is None
    assert decision.take_profit_price is None


def test_risk_agent_combines_news_and_regime_multipliers():
    from app.agents.news_agent import NewsAgentAdvisory
    risk_agent = RiskManagerAgent()
    account = AccountState(balance=10000, equity=10000)
    adjustment = get_strategy_adjustment("WEAK_TREND", volatility_percentile=50)  # already reduces risk
    advisory = NewsAgentAdvisory(
        timestamp=datetime.now(timezone.utc), block_new_trades=False, risk_multiplier=0.5,
        reasons=["Recent FOMC release"],
    )
    decision = risk_agent.decide(
        account, "EUR_USD", 1.1000, 0.0020, "BUY", adjustment, news_advisory=advisory,
    )
    # combined multiplier should be the MIN of the two (most conservative wins)
    assert decision.effective_risk_multiplier <= 0.5


# ---------- Learning Agent ----------

def make_fake_trades(n_win_a, n_loss_a, condition_a, n_win_b, n_loss_b, condition_b):
    trades = []
    for _ in range(n_win_a):
        trades.append({"outcome": "WIN", "signal_reasons": [condition_a], "profit_loss": 50.0})
    for _ in range(n_loss_a):
        trades.append({"outcome": "LOSS", "signal_reasons": [condition_a], "profit_loss": -30.0})
    for _ in range(n_win_b):
        trades.append({"outcome": "WIN", "signal_reasons": [condition_b], "profit_loss": 60.0})
    for _ in range(n_loss_b):
        trades.append({"outcome": "LOSS", "signal_reasons": [condition_b], "profit_loss": -25.0})
    return trades


def test_learning_agent_identifies_underperforming_condition():
    """Mirrors spec example: a condition with ~31% win rate should be flagged
    as underperforming / to avoid."""
    trades = make_fake_trades(
        n_win_a=8, n_loss_a=18, condition_a="RSI Oversold + Low ADX",  # ~31% win rate, 26 trades
        n_win_b=20, n_loss_b=6, condition_b="ADX Trend Confirmation",   # ~77% win rate, 26 trades
    )
    agent = LearningAgent(min_trades_for_pattern_analysis=20)
    underperforming = agent.get_underperforming_conditions(trades, win_rate_threshold=40.0)
    outperforming = agent.get_outperforming_conditions(trades, win_rate_threshold=65.0)

    assert any(c.condition == "RSI Oversold + Low ADX" for c in underperforming)
    assert any(c.condition == "ADX Trend Confirmation" for c in outperforming)


def test_learning_agent_ignores_conditions_below_min_sample_size():
    """A condition with only 5 trades shouldn't be flagged even if its win
    rate looks extreme — not enough samples to trust."""
    trades = make_fake_trades(n_win_a=0, n_loss_a=5, condition_a="Rare Condition",
                               n_win_b=20, n_loss_b=6, condition_b="Common Condition")
    agent = LearningAgent(min_trades_for_pattern_analysis=20)
    all_conditions = agent.analyze_condition_performance(trades)
    assert not any(c.condition == "Rare Condition" for c in all_conditions)


def test_learning_agent_retraining_triggered_by_win_rate_drop():
    agent = LearningAgent(retrain_win_rate_drop_threshold=0.10)
    recent_trades = [{"outcome": "LOSS"}] * 7 + [{"outcome": "WIN"}] * 3  # 30% win rate
    rec = agent.evaluate_retraining_need(
        recent_trades, baseline_win_rate=55.0, current_drawdown_pct=2.0, trades_since_last_retrain=10,
    )
    assert rec.should_retrain is True
    assert any("Win rate dropped" in r for r in rec.reasons)


def test_learning_agent_retraining_triggered_by_drawdown():
    agent = LearningAgent(retrain_drawdown_threshold_pct=8.0)
    recent_trades = [{"outcome": "WIN"}] * 5 + [{"outcome": "LOSS"}] * 5  # 50%, fine on its own
    rec = agent.evaluate_retraining_need(
        recent_trades, baseline_win_rate=50.0, current_drawdown_pct=9.5, trades_since_last_retrain=10,
    )
    assert rec.should_retrain is True
    assert any("Drawdown" in r for r in rec.reasons)


def test_learning_agent_retraining_triggered_by_trade_count():
    agent = LearningAgent(retrain_every_n_trades=100)
    recent_trades = [{"outcome": "WIN"}] * 5 + [{"outcome": "LOSS"}] * 5
    rec = agent.evaluate_retraining_need(
        recent_trades, baseline_win_rate=50.0, current_drawdown_pct=1.0, trades_since_last_retrain=105,
    )
    assert rec.should_retrain is True
    assert any("trades since last retrain" in r for r in rec.reasons)


def test_learning_agent_no_retraining_when_healthy():
    agent = LearningAgent()
    recent_trades = [{"outcome": "WIN"}] * 6 + [{"outcome": "LOSS"}] * 4  # 60% win rate
    rec = agent.evaluate_retraining_need(
        recent_trades, baseline_win_rate=55.0, current_drawdown_pct=2.0, trades_since_last_retrain=20,
    )
    assert rec.should_retrain is False


def test_learning_agent_reward_scales_by_risk_amount():
    agent = LearningAgent()
    win_trade = {"profit_loss": 200.0, "risk_amount": 100.0}
    loss_trade = {"profit_loss": -50.0, "risk_amount": 100.0}

    win_reward = agent.compute_reward(win_trade)
    loss_reward = agent.compute_reward(loss_trade)

    assert win_reward == pytest.approx(2.0)  # 2R win
    assert loss_reward == pytest.approx(-0.5)  # -0.5R loss
    assert win_reward > 0
    assert loss_reward < 0
