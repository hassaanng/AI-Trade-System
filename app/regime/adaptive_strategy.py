"""
Adaptive strategy engine. The spec is explicit: the system must never rely on
one fixed strategy. This module maps a detected regime to concrete parameter
adjustments for the signal engine and risk manager — it does not implement a
second parallel strategy, it RECONFIGURES the existing one, which is more
maintainable and means every regime's behavior goes through the same tested
signal/risk code paths.
"""
from dataclasses import dataclass
from typing import Literal

from app.regime.detector import Regime


@dataclass
class StrategyAdjustment:
    regime: Regime
    buy_threshold: float
    sell_threshold: float
    risk_pct_multiplier: float  # multiplies the configured max_risk_per_trade_pct
    atr_stop_multiplier: float
    atr_reward_multiplier: float
    require_mtf_agreement: bool
    notes: str


# Base (UPTREND/DOWNTREND-neutral) thresholds the multipliers below adjust from.
BASE_BUY_THRESHOLD = 55.0
BASE_SELL_THRESHOLD = -55.0
BASE_ATR_STOP_MULT = 1.5
BASE_ATR_REWARD_MULT = 2.25


def get_strategy_adjustment(regime: Regime, volatility_percentile: float = 50.0) -> StrategyAdjustment:
    """
    Trending markets (STRONG_UPTREND/STRONG_DOWNTREND/UPTREND/DOWNTREND):
    favor trend-following — lower the confirmation bar slightly since
    momentum conditions (MACD cross, EMA alignment, structure breaks) are
    more reliable, widen the reward target to ride the trend further.

    RANGING: favor mean-reversion — require a HIGHER confidence score before
    acting (fewer, more selective trades), tighten the reward target since
    ranges don't sustain big moves, and lean harder on RSI/Stochastic/Fib
    levels which are already weighted into the base scoring engine.

    WEAK_TREND: most uncertain regime — increase selectivity, reduce risk.

    High volatility (any regime): reduce risk multiplier further, regardless
    of trend strength, per the spec's "reduce position size in high
    volatility" requirement.
    """
    if regime in ("STRONG_UPTREND", "STRONG_DOWNTREND"):
        adj = StrategyAdjustment(
            regime=regime,
            buy_threshold=BASE_BUY_THRESHOLD - 10,
            sell_threshold=BASE_SELL_THRESHOLD + 10,
            risk_pct_multiplier=1.0,
            atr_stop_multiplier=BASE_ATR_STOP_MULT,
            atr_reward_multiplier=BASE_ATR_REWARD_MULT * 1.3,  # ride strong trends further
            require_mtf_agreement=True,
            notes="Strong trend: trend-following, lower confirmation bar, wider reward target",
        )
    elif regime in ("UPTREND", "DOWNTREND"):
        adj = StrategyAdjustment(
            regime=regime,
            buy_threshold=BASE_BUY_THRESHOLD - 5,
            sell_threshold=BASE_SELL_THRESHOLD + 5,
            risk_pct_multiplier=1.0,
            atr_stop_multiplier=BASE_ATR_STOP_MULT,
            atr_reward_multiplier=BASE_ATR_REWARD_MULT,
            require_mtf_agreement=True,
            notes="Established trend: standard trend-following parameters",
        )
    elif regime == "WEAK_TREND":
        adj = StrategyAdjustment(
            regime=regime,
            buy_threshold=BASE_BUY_THRESHOLD + 10,
            sell_threshold=BASE_SELL_THRESHOLD - 10,
            risk_pct_multiplier=0.6,
            atr_stop_multiplier=BASE_ATR_STOP_MULT * 1.1,
            atr_reward_multiplier=BASE_ATR_REWARD_MULT * 0.85,
            require_mtf_agreement=True,
            notes="Weak/unclear trend: increased selectivity, reduced risk",
        )
    else:  # RANGING
        adj = StrategyAdjustment(
            regime=regime,
            buy_threshold=BASE_BUY_THRESHOLD + 5,
            sell_threshold=BASE_SELL_THRESHOLD - 5,
            risk_pct_multiplier=0.75,
            atr_stop_multiplier=BASE_ATR_STOP_MULT * 0.85,  # tighter stops, ranges don't run far
            atr_reward_multiplier=BASE_ATR_REWARD_MULT * 0.7,  # tighter targets to match
            require_mtf_agreement=False,  # ranges are inherently choppy across TFs; relax slightly
            notes="Ranging market: mean-reversion bias, tighter stops/targets, smaller size",
        )

    # Volatility overlay applies on top of the regime adjustment, per spec:
    # "High Volatility: Reduce position size. Low Volatility: Increase selectivity."
    if volatility_percentile >= 90:
        adj.risk_pct_multiplier *= 0.5
        adj.notes += " | High volatility overlay: risk halved further"
    elif volatility_percentile <= 20:
        adj.buy_threshold += 5
        adj.sell_threshold -= 5
        adj.notes += " | Low volatility overlay: increased selectivity"

    return adj
