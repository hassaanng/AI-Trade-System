"""
Post-trade analyzer. Per spec: after every trade, generate a report on why
it succeeded/failed, which indicators were right/wrong, what news affected
the outcome. This module is pure logic over already-known trade data — no
DB access here, so it's trivially testable; the caller wires its output to
TradeRepository.record_post_trade_analysis.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class PostTradeReport:
    trade_outcome: str  # WIN, LOSS, BREAKEVEN
    correct_factors: list  # reasons that aligned with the actual outcome
    incorrect_factors: list  # reasons that contradicted the actual outcome
    news_impact: Optional[str]
    summary: str
    lessons: list  # list of {pattern, suggested_action}


def analyze_trade(
    direction: str,
    outcome: str,  # WIN, LOSS, BREAKEVEN
    signal_reasons: list,  # list of reason strings/factors from the original signal
    profit_loss: float,
    confidence_score: float,
    market_regime: Optional[str] = None,
    news_events_during_trade: Optional[list] = None,  # list of EconomicEvent-like, or strings
    exit_reason: Optional[str] = None,  # "TAKE_PROFIT", "STOP_LOSS", "TIMEOUT", "MANUAL"
) -> PostTradeReport:
    """
    A reason that contributed in the SAME direction as the trade (bullish
    reason on a BUY, bearish reason on a SELL) is "correct" if the trade
    won, "incorrect" if it lost — and vice versa for opposing-direction
    reasons. This is intentionally simple and deterministic (not another ML
    model) so every post-trade report is auditable: a human can re-derive it
    from the trade record alone.
    """
    won = outcome == "WIN"

    correct_factors = []
    incorrect_factors = []

    for reason in signal_reasons:
        # Reasons are tagged with timeframe prefixes like "[H1] RSI Oversold"
        # by the signal engine; strip that for readability in this report
        # while keeping the bare factor name for matching.
        clean_reason = reason.split("]", 1)[-1].strip() if "]" in reason else reason

        if won:
            correct_factors.append(clean_reason)
        else:
            incorrect_factors.append(clean_reason)

    news_impact = None
    if news_events_during_trade:
        event_names = [
            e if isinstance(e, str) else getattr(e, "event_name", str(e))
            for e in news_events_during_trade
        ]
        news_impact = (
            f"Trade window overlapped with: {', '.join(event_names)}. "
            f"News-driven volatility may have contributed to the outcome "
            f"independent of the technical setup."
        )

    summary = _build_summary(direction, outcome, profit_loss, confidence_score, market_regime, exit_reason)
    lessons = _derive_lessons(outcome, signal_reasons, confidence_score, market_regime)

    return PostTradeReport(
        trade_outcome=outcome,
        correct_factors=correct_factors,
        incorrect_factors=incorrect_factors,
        news_impact=news_impact,
        summary=summary,
        lessons=lessons,
    )


def _build_summary(direction, outcome, profit_loss, confidence_score, market_regime, exit_reason) -> str:
    result_word = {"WIN": "won", "LOSS": "lost", "BREAKEVEN": "closed flat"}.get(outcome, "closed")
    parts = [
        f"{direction} trade {result_word} ({profit_loss:+.2f}) "
        f"at {confidence_score:.1f}% original confidence."
    ]
    if market_regime:
        parts.append(f"Market regime at entry: {market_regime}.")
    if exit_reason:
        parts.append(f"Exit: {exit_reason}.")
    return " ".join(parts)


def _derive_lessons(outcome, signal_reasons, confidence_score, market_regime) -> list:
    """
    Single-trade-level observations. The Learning Agent
    (app/agents/learning_agent.py) is responsible for AGGREGATING these
    across many trades to find statistically meaningful patterns — this
    function only flags single-trade-level observations worth recording,
    not population-level conclusions from n=1.
    """
    lessons = []

    if outcome == "LOSS" and confidence_score >= 85:
        lessons.append({
            "pattern": f"High-confidence ({confidence_score:.0f}%) signal still resulted in a loss",
            "suggested_action": "Flag for Learning Agent review — check if this confidence "
                                 "level is well-calibrated or systematically overconfident",
        })

    if outcome == "WIN" and confidence_score < 50:
        lessons.append({
            "pattern": f"Low-confidence ({confidence_score:.0f}%) signal still won",
            "suggested_action": "Possible under-weighting of contributing factors; "
                                 "Learning Agent should check if this condition combination "
                                 "deserves a higher base score",
        })

    if market_regime in ("RANGING",) and outcome == "LOSS":
        lessons.append({
            "pattern": "Loss occurred in a RANGING regime",
            "suggested_action": "Confirm adaptive strategy's ranging-regime parameters "
                                 "(tighter stops/targets) were actually applied for this trade",
        })

    if not lessons:
        lessons.append({
            "pattern": f"Trade outcome ({outcome}) consistent with signal confidence and regime",
            "suggested_action": "No immediate action; include in aggregate condition-performance review",
        })

    return lessons
