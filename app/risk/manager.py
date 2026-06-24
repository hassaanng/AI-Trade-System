"""
Risk management engine. Institutional-grade controls.

Design philosophy: this module NEVER trusts the caller to have already
checked limits. Every function that sizes a trade or approves an action
re-validates from scratch against current account state. The cost of being
paranoid here is a few extra lines of code; the cost of NOT being paranoid
is blowing up a real account.

Hard rule: this module computes sizes and approvals. It does NOT place
orders. Order execution lives elsewhere and must call
RiskManager.approve_trade() and use exactly the lot_size it returns —
never a value computed independently.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional, Literal
from decimal import Decimal, ROUND_DOWN

PIP_SIZE = {
    # JPY pairs use 2 decimal places (1 pip = 0.01); most others use 4 (1 pip = 0.0001)
    "default": 0.0001,
    "JPY": 0.01,
}


def get_pip_size(instrument: str) -> float:
    return PIP_SIZE["JPY"] if "JPY" in instrument else PIP_SIZE["default"]


@dataclass
class AccountState:
    """Snapshot of account state needed to make risk decisions. The caller
    (broker integration layer) is responsible for keeping this fresh —
    stale balance data here means wrong risk decisions."""
    balance: float
    equity: float
    currency: str = "USD"
    open_positions_count: int = 0
    daily_starting_equity: float = None  # equity at start of trading day (UTC)
    weekly_starting_equity: float = None  # equity at start of trading week
    peak_equity: float = None  # all-time high equity, for drawdown calc

    def __post_init__(self):
        if self.daily_starting_equity is None:
            self.daily_starting_equity = self.equity
        if self.weekly_starting_equity is None:
            self.weekly_starting_equity = self.equity
        if self.peak_equity is None:
            self.peak_equity = self.equity


@dataclass
class RiskLimits:
    max_risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_drawdown_pct: float = 10.0
    max_open_positions: int = 5
    max_risk_per_instrument_pct: float = 2.0  # cap on concurrent exposure to one pair
    min_risk_reward_ratio: float = 1.2
    kill_switch_enabled: bool = True


@dataclass
class TradeApproval:
    approved: bool
    lot_size: float
    risk_amount: float
    risk_pct: float
    rejection_reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


class KillSwitchTripped(Exception):
    """Raised when a hard safety limit is breached. Trading must halt entirely,
    not just reject the one trade, when this fires."""
    pass


class RiskManager:
    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()
        self._kill_switch_active = False
        self._kill_switch_reason: Optional[str] = None

    @property
    def is_halted(self) -> bool:
        return self._kill_switch_active

    def trip_kill_switch(self, reason: str):
        self._kill_switch_active = True
        self._kill_switch_reason = reason

    def reset_kill_switch(self):
        """Requires deliberate human action to call this in production —
        never auto-reset. Left as an explicit method for that reason."""
        self._kill_switch_active = False
        self._kill_switch_reason = None

    def check_daily_loss_limit(self, account: AccountState) -> Optional[str]:
        if account.daily_starting_equity <= 0:
            return None
        loss_pct = (account.daily_starting_equity - account.equity) / account.daily_starting_equity * 100
        if loss_pct >= self.limits.max_daily_loss_pct:
            return f"Daily loss limit breached: {loss_pct:.2f}% >= {self.limits.max_daily_loss_pct}%"
        return None

    def check_weekly_loss_limit(self, account: AccountState) -> Optional[str]:
        if account.weekly_starting_equity <= 0:
            return None
        loss_pct = (account.weekly_starting_equity - account.equity) / account.weekly_starting_equity * 100
        if loss_pct >= self.limits.max_weekly_loss_pct:
            return f"Weekly loss limit breached: {loss_pct:.2f}% >= {self.limits.max_weekly_loss_pct}%"
        return None

    def check_max_drawdown(self, account: AccountState) -> Optional[str]:
        if account.peak_equity <= 0:
            return None
        drawdown_pct = (account.peak_equity - account.equity) / account.peak_equity * 100
        if drawdown_pct >= self.limits.max_drawdown_pct:
            return f"Max drawdown breached: {drawdown_pct:.2f}% >= {self.limits.max_drawdown_pct}%"
        return None

    def run_account_level_checks(self, account: AccountState) -> None:
        """
        Run ALL account-level hard checks. Raises KillSwitchTripped if any
        breach. Call this before EVERY trade decision, not just at startup —
        account state changes between calls.
        """
        if not self.limits.kill_switch_enabled:
            return

        if self._kill_switch_active:
            raise KillSwitchTripped(f"Kill switch already active: {self._kill_switch_reason}")

        for check in (self.check_daily_loss_limit, self.check_weekly_loss_limit, self.check_max_drawdown):
            reason = check(account)
            if reason:
                self.trip_kill_switch(reason)
                raise KillSwitchTripped(reason)

    def calculate_position_size(
        self,
        account: AccountState,
        entry_price: float,
        stop_loss_price: float,
        instrument: str,
        risk_pct: Optional[float] = None,
        pip_value_per_lot: float = 10.0,  # account-currency value of 1 pip for 1 standard lot;
                                            # caller should supply the broker's real figure when known
    ) -> tuple:
        """
        Returns (lot_size, risk_amount, risk_pct_used).

        Position sizing formula:
            risk_amount = equity * risk_pct
            stop_distance_pips = |entry - stop_loss| / pip_size
            lot_size = risk_amount / (stop_distance_pips * pip_value_per_lot)

        This is THE formula that determines how much money is on the line per
        trade. Errors here compound across every trade, so it's covered by
        hand-computed tests, not just smoke tests.
        """
        risk_pct = risk_pct if risk_pct is not None else self.limits.max_risk_per_trade_pct
        risk_pct = min(risk_pct, self.limits.max_risk_per_trade_pct)  # never allow override above the hard cap

        if entry_price == stop_loss_price:
            raise ValueError("Stop loss cannot equal entry price — undefined risk distance")

        pip_size = get_pip_size(instrument)
        # Round to 1 decimal pip before further math. Binary floating point
        # makes "exactly 50 pips" come out as 50.00000000000115 or similar,
        # which then silently truncates the lot size down a full increment
        # after ROUND_DOWN below (e.g. 0.20 -> 0.19). A tenth of a pip has no
        # economic meaning here, so rounding it away is correct, not lossy.
        stop_distance_pips = round(abs(entry_price - stop_loss_price) / pip_size, 1)

        risk_amount = account.equity * (risk_pct / 100.0)

        if stop_distance_pips <= 0 or pip_value_per_lot <= 0:
            raise ValueError("Invalid stop distance or pip value — cannot size position")

        raw_lot_size = risk_amount / (stop_distance_pips * pip_value_per_lot)

        # Round DOWN to broker's typical lot precision (0.01 lots / micro-lot
        # granularity). Rounding down, never up, so we never risk more than
        # the calculated amount.
        lot_size = float(
            Decimal(str(raw_lot_size)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        )

        # recompute actual risk_amount based on the rounded lot size, since
        # rounding down means we're risking slightly LESS than risk_pct, never more
        actual_risk_amount = lot_size * stop_distance_pips * pip_value_per_lot
        actual_risk_pct = (actual_risk_amount / account.equity * 100.0) if account.equity > 0 else 0.0

        return lot_size, actual_risk_amount, actual_risk_pct

    def approve_trade(
        self,
        account: AccountState,
        instrument: str,
        entry_price: float,
        stop_loss_price: float,
        take_profit_price: Optional[float],
        direction: Literal["BUY", "SELL"],
        existing_exposure_pct_by_instrument: Optional[dict] = None,
        market_regime: Optional[str] = None,
        volatility_percentile: Optional[float] = None,
        pip_value_per_lot: float = 10.0,
    ) -> TradeApproval:
        """
        The single entry point execution code should call before placing ANY
        order. Re-validates everything from current state — never trust a
        cached decision from earlier in the pipeline.
        """
        rejection_reasons = []
        warnings = []

        try:
            self.run_account_level_checks(account)
        except KillSwitchTripped as e:
            return TradeApproval(approved=False, lot_size=0.0, risk_amount=0.0, risk_pct=0.0,
                                  rejection_reasons=[f"KILL SWITCH: {e}"])

        if account.open_positions_count >= self.limits.max_open_positions:
            rejection_reasons.append(
                f"Max open positions reached: {account.open_positions_count} >= {self.limits.max_open_positions}"
            )

        # direction sanity: stop loss must be on the correct side of entry
        if direction == "BUY" and stop_loss_price >= entry_price:
            rejection_reasons.append("BUY stop loss must be below entry price")
        if direction == "SELL" and stop_loss_price <= entry_price:
            rejection_reasons.append("SELL stop loss must be above entry price")

        # risk:reward check
        if take_profit_price is not None and not rejection_reasons:
            risk_distance = abs(entry_price - stop_loss_price)
            reward_distance = abs(take_profit_price - entry_price)
            rr_ratio = reward_distance / risk_distance if risk_distance > 0 else 0
            if rr_ratio < self.limits.min_risk_reward_ratio:
                rejection_reasons.append(
                    f"Risk:Reward ratio {rr_ratio:.2f} below minimum {self.limits.min_risk_reward_ratio}"
                )

        # adaptive risk: reduce size in high volatility, per ADAPTIVE_STRATEGY_ENGINE spec
        effective_risk_pct = self.limits.max_risk_per_trade_pct
        if volatility_percentile is not None:
            if volatility_percentile >= 90:
                effective_risk_pct *= 0.5
                warnings.append("High volatility regime: risk per trade halved")
            elif volatility_percentile <= 20:
                effective_risk_pct *= 1.0  # low vol: no size boost, just noted as a more selective regime
                warnings.append("Low volatility regime: position sized normally, signal selectivity should increase upstream")

        if rejection_reasons:
            return TradeApproval(approved=False, lot_size=0.0, risk_amount=0.0, risk_pct=0.0,
                                  rejection_reasons=rejection_reasons, warnings=warnings)

        lot_size, risk_amount, actual_risk_pct = self.calculate_position_size(
            account, entry_price, stop_loss_price, instrument,
            risk_pct=effective_risk_pct, pip_value_per_lot=pip_value_per_lot,
        )

        # per-instrument concentration check, using the size we're about to add
        if existing_exposure_pct_by_instrument:
            existing = existing_exposure_pct_by_instrument.get(instrument, 0.0)
            if existing + actual_risk_pct > self.limits.max_risk_per_instrument_pct:
                return TradeApproval(
                    approved=False, lot_size=0.0, risk_amount=0.0, risk_pct=0.0,
                    rejection_reasons=[
                        f"Instrument concentration limit: existing {existing:.2f}% + new "
                        f"{actual_risk_pct:.2f}% > {self.limits.max_risk_per_instrument_pct}%"
                    ],
                    warnings=warnings,
                )

        if lot_size <= 0:
            return TradeApproval(approved=False, lot_size=0.0, risk_amount=0.0, risk_pct=0.0,
                                  rejection_reasons=["Calculated lot size rounds to zero — risk amount too small relative to stop distance"],
                                  warnings=warnings)

        return TradeApproval(
            approved=True,
            lot_size=lot_size,
            risk_amount=round(risk_amount, 2),
            risk_pct=round(actual_risk_pct, 4),
            warnings=warnings,
        )
