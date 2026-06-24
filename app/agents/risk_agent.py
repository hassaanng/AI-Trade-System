"""
AI Risk Manager Agent. Per spec: risk control, lot sizing, exposure limits,
drawdown protection. Wraps app/risk/manager.py with awareness of the news
agent's advisory (so risk decisions account for upcoming events, not just
account state) and the adaptive strategy's regime-based risk multiplier.
"""
from dataclasses import dataclass
from typing import Optional

from app.risk.manager import RiskManager, AccountState, TradeApproval, RiskLimits
from app.risk.stop_loss import calculate_atr_stop_take_profit
from app.agents.news_agent import NewsAgentAdvisory
from app.regime.adaptive_strategy import StrategyAdjustment


@dataclass
class RiskAgentDecision:
    approval: TradeApproval
    blocked_by_news: bool
    effective_risk_multiplier: float
    notes: list
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None


class RiskManagerAgent:
    def __init__(self, risk_manager: Optional[RiskManager] = None):
        self.risk_manager = risk_manager or RiskManager()

    def decide(
        self,
        account: AccountState,
        instrument: str,
        entry_price: float,
        atr: float,
        direction: str,
        strategy_adjustment: StrategyAdjustment,
        news_advisory: Optional[NewsAgentAdvisory] = None,
        existing_exposure_pct_by_instrument: Optional[dict] = None,
        pip_value_per_lot: float = 10.0,
    ) -> RiskAgentDecision:
        notes = []

        if news_advisory and news_advisory.block_new_trades:
            from app.risk.manager import TradeApproval as _TA
            return RiskAgentDecision(
                approval=_TA(approved=False, lot_size=0.0, risk_amount=0.0, risk_pct=0.0,
                             rejection_reasons=["Blocked by news agent: " + "; ".join(news_advisory.reasons)]),
                blocked_by_news=True,
                effective_risk_multiplier=0.0,
                notes=["High-impact news event imminent — no new trades per AI News Agent"],
            )

        levels = calculate_atr_stop_take_profit(
            entry_price, atr, direction,
            atr_stop_multiplier=strategy_adjustment.atr_stop_multiplier,
            atr_reward_multiplier=strategy_adjustment.atr_reward_multiplier,
        )

        effective_multiplier = strategy_adjustment.risk_pct_multiplier
        if news_advisory:
            effective_multiplier = min(effective_multiplier, news_advisory.risk_multiplier)
            if news_advisory.risk_multiplier < 1.0:
                notes.append(f"News agent reduced risk multiplier to {news_advisory.risk_multiplier}")

        base_risk_pct = self.risk_manager.limits.max_risk_per_trade_pct
        adjusted_risk_pct = base_risk_pct * effective_multiplier
        notes.append(
            f"Regime/news-adjusted risk: {adjusted_risk_pct:.3f}% "
            f"(base {base_risk_pct}% x multiplier {effective_multiplier:.2f})"
        )

        approval = self.risk_manager.approve_trade(
            account, instrument, entry_price, levels.stop_loss, levels.take_profit, direction,
            existing_exposure_pct_by_instrument=existing_exposure_pct_by_instrument,
            volatility_percentile=None,  # already folded into effective_multiplier via strategy_adjustment
            pip_value_per_lot=pip_value_per_lot,
        )

        # re-apply the regime/news multiplier on top of approve_trade's own
        # sizing (which only knows about its own volatility_percentile param,
        # not the agent-level combined multiplier) by recomputing position
        # size at the adjusted risk percentage when approved
        if approval.approved and effective_multiplier != 1.0:
            lot_size, risk_amount, risk_pct = self.risk_manager.calculate_position_size(
                account, entry_price, levels.stop_loss, instrument,
                risk_pct=adjusted_risk_pct, pip_value_per_lot=pip_value_per_lot,
            )
            from app.risk.manager import TradeApproval as _TA
            approval = _TA(
                approved=lot_size > 0, lot_size=lot_size, risk_amount=risk_amount,
                risk_pct=risk_pct, rejection_reasons=[] if lot_size > 0 else ["Adjusted size rounds to zero"],
                warnings=approval.warnings,
            )

        return RiskAgentDecision(
            approval=approval, blocked_by_news=False,
            effective_risk_multiplier=effective_multiplier, notes=notes,
            stop_loss_price=levels.stop_loss, take_profit_price=levels.take_profit,
        )
