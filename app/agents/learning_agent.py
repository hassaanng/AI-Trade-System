"""
AI Learning Agent. Per spec: track wins, losses, accuracy, mistakes, suggest
retraining. Operates on completed trade records (the Trade/PostTradeAnalysis
DB rows) rather than live indicator data — this is the "looking backward to
improve the future" half of the system, distinct from the Market Analyst
Agent's "looking forward to decide now."
"""
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict
import pandas as pd
import numpy as np


@dataclass
class ConditionPerformance:
    condition: str  # e.g. "RSI Oversold", "ADX Trend Confirmation"
    win_count: int
    loss_count: int
    total_count: int
    win_rate: float
    avg_profit_loss: float


@dataclass
class RetrainingRecommendation:
    should_retrain: bool
    reasons: list = field(default_factory=list)
    current_win_rate: Optional[float] = None
    baseline_win_rate: Optional[float] = None
    current_drawdown_pct: Optional[float] = None


class LearningAgent:
    def __init__(
        self,
        min_trades_for_pattern_analysis: int = 20,
        retrain_win_rate_drop_threshold: float = 0.10,  # 10 percentage points below baseline
        retrain_drawdown_threshold_pct: float = 8.0,
        retrain_every_n_trades: int = 100,
    ):
        self.min_trades_for_pattern_analysis = min_trades_for_pattern_analysis
        self.retrain_win_rate_drop_threshold = retrain_win_rate_drop_threshold
        self.retrain_drawdown_threshold_pct = retrain_drawdown_threshold_pct
        self.retrain_every_n_trades = retrain_every_n_trades

    def analyze_condition_performance(self, closed_trades: list) -> list:
        """
        closed_trades: list of dicts/objects with at least
        {signal_reasons: list[str], outcome: "WIN"|"LOSS", profit_loss: float}.

        Per spec examples:
          "RSI<30 + ADX<15 -> Success Rate 31% -> Avoid trade"
          "ADX>30 + Trend Alignment -> Success Rate 78% -> Increase confidence"

        This implements the general mechanism: break down win rate BY
        CONDITION (not by fixed hardcoded combos), so new patterns surface
        automatically rather than needing a human to hardcode every
        condition combination the spec happens to mention as an example.
        """
        condition_stats = defaultdict(lambda: {"win": 0, "loss": 0, "pnl": []})

        for trade in closed_trades:
            outcome = trade.get("outcome") if isinstance(trade, dict) else trade.outcome
            reasons = trade.get("signal_reasons") if isinstance(trade, dict) else trade.signal_reasons
            pnl = trade.get("profit_loss") if isinstance(trade, dict) else trade.profit_loss

            if outcome not in ("WIN", "LOSS") or not reasons:
                continue

            for condition in reasons:
                if outcome == "WIN":
                    condition_stats[condition]["win"] += 1
                else:
                    condition_stats[condition]["loss"] += 1
                condition_stats[condition]["pnl"].append(pnl or 0.0)

        results = []
        for condition, stats in condition_stats.items():
            total = stats["win"] + stats["loss"]
            if total < self.min_trades_for_pattern_analysis:
                continue  # not enough samples to draw a conclusion yet
            win_rate = stats["win"] / total * 100
            avg_pnl = float(np.mean(stats["pnl"])) if stats["pnl"] else 0.0
            results.append(ConditionPerformance(
                condition=condition, win_count=stats["win"], loss_count=stats["loss"],
                total_count=total, win_rate=round(win_rate, 2), avg_profit_loss=round(avg_pnl, 2),
            ))

        return sorted(results, key=lambda c: c.win_rate)

    def get_underperforming_conditions(self, closed_trades: list, win_rate_threshold: float = 40.0) -> list:
        """Conditions to consider de-weighting or avoiding — mirrors the
        spec's 'RSI<30 + ADX<15 -> 31% -> avoid' example."""
        all_conditions = self.analyze_condition_performance(closed_trades)
        return [c for c in all_conditions if c.win_rate < win_rate_threshold]

    def get_outperforming_conditions(self, closed_trades: list, win_rate_threshold: float = 65.0) -> list:
        """Conditions to consider up-weighting — mirrors the spec's
        'ADX>30 + Trend Alignment -> 78% -> increase confidence' example."""
        all_conditions = self.analyze_condition_performance(closed_trades)
        return [c for c in all_conditions if c.win_rate > win_rate_threshold]

    def evaluate_retraining_need(
        self,
        recent_trades: list,  # most recent N trades, chronologically ordered
        baseline_win_rate: float,
        current_drawdown_pct: float,
        trades_since_last_retrain: int,
    ) -> RetrainingRecommendation:
        """
        Per AUTO_RETRAINING_SYSTEM spec: trigger retraining when accuracy
        drops, win rate drops, drawdown rises, every X trades, or every week
        (the weekly cadence is a scheduling concern handled by the caller's
        cron/scheduler, not this method — this method handles the
        performance-triggered conditions).
        """
        reasons = []
        should_retrain = False

        wins = sum(1 for t in recent_trades if (t.get("outcome") if isinstance(t, dict) else t.outcome) == "WIN")
        total = len(recent_trades)
        current_win_rate = (wins / total * 100) if total > 0 else None

        if current_win_rate is not None and baseline_win_rate > 0:
            drop = baseline_win_rate - current_win_rate
            if drop >= self.retrain_win_rate_drop_threshold * 100:
                should_retrain = True
                reasons.append(
                    f"Win rate dropped {drop:.1f} points below baseline "
                    f"({current_win_rate:.1f}% vs baseline {baseline_win_rate:.1f}%)"
                )

        if current_drawdown_pct >= self.retrain_drawdown_threshold_pct:
            should_retrain = True
            reasons.append(
                f"Drawdown {current_drawdown_pct:.1f}% exceeds retraining threshold "
                f"{self.retrain_drawdown_threshold_pct}%"
            )

        if trades_since_last_retrain >= self.retrain_every_n_trades:
            should_retrain = True
            reasons.append(
                f"{trades_since_last_retrain} trades since last retrain "
                f"(threshold: {self.retrain_every_n_trades})"
            )

        return RetrainingRecommendation(
            should_retrain=should_retrain, reasons=reasons,
            current_win_rate=current_win_rate, baseline_win_rate=baseline_win_rate,
            current_drawdown_pct=current_drawdown_pct,
        )

    def compute_reward(self, trade) -> float:
        """
        Reinforcement-learning-style reward per REINFORCEMENT_LEARNING spec:
        win -> positive reward, loss -> negative reward. Scaled by the
        trade's R-multiple (profit/loss relative to risk amount) rather than
        raw currency, so the reward signal is comparable across trades of
        different sizes.
        """
        pnl = trade.get("profit_loss") if isinstance(trade, dict) else trade.profit_loss
        risk_amount = trade.get("risk_amount") if isinstance(trade, dict) else getattr(trade, "risk_amount", None)

        if risk_amount and risk_amount > 0:
            return round(float(pnl) / float(risk_amount), 4)
        # fallback if risk_amount unavailable: simple sign-scaled reward
        return 1.0 if pnl > 0 else (-1.0 if pnl < 0 else 0.0)
