"""
Tests for the risk management engine. Position sizing math is verified
against hand calculations — this is the module where a sign error or
off-by-factor-of-10 bug translates directly into real account losses.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from app.risk.manager import (
    RiskManager, RiskLimits, AccountState, KillSwitchTripped, get_pip_size
)
from app.risk.stop_loss import calculate_atr_stop_take_profit


def test_pip_size_jpy_vs_default():
    assert get_pip_size("USD_JPY") == 0.01
    assert get_pip_size("EUR_USD") == 0.0001
    assert get_pip_size("GBP_JPY") == 0.01


def test_position_size_hand_computed_eur_usd():
    """
    Account equity: $10,000. Risk per trade: 1% = $100.
    Entry 1.1000, Stop 1.0950 -> 50 pips of risk (pip_size 0.0001).
    pip_value_per_lot = $10 (standard for most USD-quote pairs at 1 std lot).
    lot_size = 100 / (50 * 10) = 0.20 lots exactly.
    """
    rm = RiskManager(RiskLimits(max_risk_per_trade_pct=1.0))
    account = AccountState(balance=10000, equity=10000)

    lot_size, risk_amount, risk_pct = rm.calculate_position_size(
        account, entry_price=1.1000, stop_loss_price=1.0950,
        instrument="EUR_USD", pip_value_per_lot=10.0,
    )

    assert lot_size == pytest.approx(0.20, abs=1e-6)
    assert risk_amount == pytest.approx(100.0, abs=0.5)
    assert risk_pct == pytest.approx(1.0, abs=0.05)


def test_position_size_never_exceeds_requested_risk_after_rounding():
    """
    Rounding DOWN to 0.01 lots means actual risk should always be <= requested,
    never more. Use numbers that don't divide evenly to force rounding.
    """
    rm = RiskManager(RiskLimits(max_risk_per_trade_pct=1.0))
    account = AccountState(balance=7777, equity=7777)

    lot_size, risk_amount, risk_pct = rm.calculate_position_size(
        account, entry_price=1.08765, stop_loss_price=1.08234,
        instrument="EUR_USD", pip_value_per_lot=10.0,
    )
    requested_risk = 7777 * 0.01
    assert risk_amount <= requested_risk + 1e-6, "Actual risk must never exceed requested risk after rounding"


def test_position_size_jpy_pair_uses_correct_pip_size():
    """
    USD_JPY: entry 150.00, stop 149.50 -> 50 pips (pip_size=0.01, so 0.50/0.01=50).
    Same math as the EUR_USD case above given equal pip count.
    """
    rm = RiskManager(RiskLimits(max_risk_per_trade_pct=1.0))
    account = AccountState(balance=10000, equity=10000)

    lot_size, risk_amount, risk_pct = rm.calculate_position_size(
        account, entry_price=150.00, stop_loss_price=149.50,
        instrument="USD_JPY", pip_value_per_lot=10.0,
    )
    assert lot_size == pytest.approx(0.20, abs=1e-6)


def test_zero_stop_distance_raises():
    rm = RiskManager()
    account = AccountState(balance=10000, equity=10000)
    with pytest.raises(ValueError):
        rm.calculate_position_size(account, entry_price=1.1000, stop_loss_price=1.1000,
                                    instrument="EUR_USD")


def test_risk_pct_capped_at_limit_even_if_caller_requests_more():
    """A caller passing risk_pct=5.0 must be clamped to the configured hard cap."""
    rm = RiskManager(RiskLimits(max_risk_per_trade_pct=1.0))
    account = AccountState(balance=10000, equity=10000)

    lot_size, risk_amount, risk_pct = rm.calculate_position_size(
        account, entry_price=1.1000, stop_loss_price=1.0950,
        instrument="EUR_USD", risk_pct=5.0, pip_value_per_lot=10.0,
    )
    assert risk_pct <= 1.0 + 0.05  # small tolerance for rounding


# ---------- Kill switch / hard limits ----------

def test_daily_loss_limit_trips_kill_switch():
    rm = RiskManager(RiskLimits(max_daily_loss_pct=3.0))
    account = AccountState(balance=10000, equity=9650, daily_starting_equity=10000)
    # loss = 3.5% > 3.0% limit
    with pytest.raises(KillSwitchTripped):
        rm.run_account_level_checks(account)
    assert rm.is_halted


def test_weekly_loss_limit_trips_kill_switch():
    rm = RiskManager(RiskLimits(max_weekly_loss_pct=6.0))
    account = AccountState(balance=10000, equity=9300, weekly_starting_equity=10000)
    with pytest.raises(KillSwitchTripped):
        rm.run_account_level_checks(account)


def test_max_drawdown_trips_kill_switch():
    rm = RiskManager(RiskLimits(max_drawdown_pct=10.0))
    account = AccountState(balance=8900, equity=8900, peak_equity=10000)
    with pytest.raises(KillSwitchTripped):
        rm.run_account_level_checks(account)


def test_kill_switch_blocks_all_subsequent_trades_until_manual_reset():
    rm = RiskManager(RiskLimits(max_daily_loss_pct=3.0))
    account_bad = AccountState(balance=10000, equity=9600, daily_starting_equity=10000)

    approval1 = rm.approve_trade(account_bad, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY")
    assert approval1.approved is False
    assert any("KILL SWITCH" in r for r in approval1.rejection_reasons)

    # even with a perfectly healthy account afterward, kill switch stays tripped
    account_healthy = AccountState(balance=10000, equity=10000, daily_starting_equity=10000)
    approval2 = rm.approve_trade(account_healthy, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY")
    assert approval2.approved is False, "Kill switch must persist until explicit reset, not clear itself"

    rm.reset_kill_switch()
    approval3 = rm.approve_trade(account_healthy, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY")
    assert approval3.approved is True


def test_no_kill_switch_when_disabled_in_limits():
    """If kill_switch_enabled=False, account-level checks should be skipped entirely."""
    rm = RiskManager(RiskLimits(kill_switch_enabled=False, max_daily_loss_pct=3.0))
    account = AccountState(balance=10000, equity=9000, daily_starting_equity=10000)
    rm.run_account_level_checks(account)  # should NOT raise
    assert not rm.is_halted


# ---------- Trade approval logic ----------

def test_approve_trade_rejects_wrong_side_stop_loss_for_buy():
    rm = RiskManager()
    account = AccountState(balance=10000, equity=10000)
    approval = rm.approve_trade(account, "EUR_USD", entry_price=1.1000,
                                 stop_loss_price=1.1050,  # WRONG: above entry for a BUY
                                 take_profit_price=1.1100, direction="BUY")
    assert approval.approved is False
    assert any("below entry" in r for r in approval.rejection_reasons)


def test_approve_trade_rejects_wrong_side_stop_loss_for_sell():
    rm = RiskManager()
    account = AccountState(balance=10000, equity=10000)
    approval = rm.approve_trade(account, "EUR_USD", entry_price=1.1000,
                                 stop_loss_price=1.0950,  # WRONG: below entry for a SELL
                                 take_profit_price=1.0900, direction="SELL")
    assert approval.approved is False
    assert any("above entry" in r for r in approval.rejection_reasons)


def test_approve_trade_rejects_poor_risk_reward():
    rm = RiskManager(RiskLimits(min_risk_reward_ratio=1.5))
    account = AccountState(balance=10000, equity=10000)
    # risk 50 pips, reward only 40 pips -> RR 0.8, below 1.5 minimum
    approval = rm.approve_trade(account, "EUR_USD", entry_price=1.1000,
                                 stop_loss_price=1.0950, take_profit_price=1.1040, direction="BUY")
    assert approval.approved is False
    assert any("Risk:Reward" in r for r in approval.rejection_reasons)


def test_approve_trade_accepts_valid_buy_setup():
    rm = RiskManager(RiskLimits(min_risk_reward_ratio=1.2, max_risk_per_trade_pct=1.0))
    account = AccountState(balance=10000, equity=10000)
    approval = rm.approve_trade(account, "EUR_USD", entry_price=1.1000,
                                 stop_loss_price=1.0950, take_profit_price=1.1100, direction="BUY")
    assert approval.approved is True
    assert approval.lot_size > 0
    assert approval.risk_pct <= 1.05


def test_approve_trade_rejects_when_max_positions_reached():
    rm = RiskManager(RiskLimits(max_open_positions=3))
    account = AccountState(balance=10000, equity=10000, open_positions_count=3)
    approval = rm.approve_trade(account, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY")
    assert approval.approved is False
    assert any("Max open positions" in r for r in approval.rejection_reasons)


def test_approve_trade_rejects_instrument_concentration_breach():
    rm = RiskManager(RiskLimits(max_risk_per_instrument_pct=2.0, max_risk_per_trade_pct=1.5))
    account = AccountState(balance=10000, equity=10000)
    approval = rm.approve_trade(
        account, "EUR_USD", entry_price=1.1000, stop_loss_price=1.0950,
        take_profit_price=1.1100, direction="BUY",
        existing_exposure_pct_by_instrument={"EUR_USD": 1.8},  # 1.8% already + ~1.5% new > 2.0% cap
    )
    assert approval.approved is False
    assert any("concentration" in r.lower() for r in approval.rejection_reasons)


def test_high_volatility_halves_risk_per_trade():
    rm = RiskManager(RiskLimits(max_risk_per_trade_pct=1.0, min_risk_reward_ratio=1.0))
    account = AccountState(balance=10000, equity=10000)

    normal = rm.approve_trade(account, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY", volatility_percentile=50)
    high_vol = rm.approve_trade(account, "EUR_USD", 1.1000, 1.0950, 1.1100, "BUY", volatility_percentile=95)

    assert high_vol.risk_pct < normal.risk_pct
    assert any("halved" in w for w in high_vol.warnings)


# ---------- ATR-based stop loss ----------

def test_atr_stop_take_profit_buy_hand_computed():
    """
    ATR=0.0020, stop_mult=1.5, reward_mult=2.25 (these defaults force exactly 1.5 R:R).
    Entry 1.1000 BUY:
      stop_distance = 0.0020*1.5 = 0.0030 -> stop_loss = 1.0970
      reward_distance = 0.0020*2.25 = 0.0045 -> take_profit = 1.1045
      RR = 0.0045/0.0030 = 1.5
    """
    levels = calculate_atr_stop_take_profit(entry_price=1.1000, atr=0.0020, direction="BUY")
    assert levels.stop_loss == pytest.approx(1.0970, abs=1e-6)
    assert levels.take_profit == pytest.approx(1.1045, abs=1e-6)
    assert levels.risk_reward_ratio == pytest.approx(1.5, abs=1e-4)


def test_atr_stop_take_profit_sell_mirrors_buy():
    levels = calculate_atr_stop_take_profit(entry_price=1.1000, atr=0.0020, direction="SELL")
    assert levels.stop_loss == pytest.approx(1.1030, abs=1e-6)
    assert levels.take_profit == pytest.approx(1.0955, abs=1e-6)


def test_atr_zero_raises():
    with pytest.raises(ValueError):
        calculate_atr_stop_take_profit(entry_price=1.1000, atr=0.0, direction="BUY")
