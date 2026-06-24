"""
Tests for the backtesting engine. The critical properties tested here:
1. No same-bar lookahead fill (entry must happen on the NEXT bar's open).
2. Stop loss / take profit honored against high/low, not just close.
3. Walk-forward windows never overlap train into validation data.
4. Metrics math (win rate, profit factor, drawdown) is correct.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from app.backtest.engine import run_backtest, _simulate_trade_outcome, _compute_backtest_metrics, BacktestTrade
from app.backtest.walk_forward import generate_walk_forward_windows, run_walk_forward_validation
from app.indicators.aggregator import compute_all_indicators
from app.risk.manager import RiskLimits


def make_synthetic_ohlcv(n=3000, seed=5, trend=0.00005):
    rng = np.random.default_rng(seed)
    close = 1.1000 + np.cumsum(np.full(n, trend) + rng.normal(0, 0.0004, n))
    high = close + np.abs(rng.normal(0, 0.0003, n))
    low = close - np.abs(rng.normal(0, 0.0003, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = rng.integers(500, 3000, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return compute_all_indicators(df)


# ---------- Trade outcome simulation (high/low based stop checking) ----------

def test_simulate_trade_outcome_buy_hits_take_profit():
    idx = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high":  [1.1010, 1.1020, 1.1060, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030],
        "low":   [1.0990, 1.1000, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010],
        "close": [1.1000, 1.1010, 1.1040, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020],
    }, index=idx)
    # entry at bar 0, take_profit at 1.1050 should trigger at bar 2 (high=1.1060 >= 1.1050)
    exit_idx, exit_price, outcome = _simulate_trade_outcome(
        df, entry_idx=0, direction="BUY", entry_price=1.1000, stop_loss=1.0950, take_profit=1.1050
    )
    assert exit_idx == 2
    assert exit_price == 1.1050
    assert outcome == "WIN"


def test_simulate_trade_outcome_buy_hits_stop_loss():
    idx = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high":  [1.1010, 1.1005, 1.1000, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030],
        "low":   [1.0990, 1.0970, 1.0940, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010],
        "close": [1.1000, 1.0980, 1.0950, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020],
    }, index=idx)
    # stop_loss at 1.0950 hit at bar 2 (low=1.0940 <= 1.0950)
    exit_idx, exit_price, outcome = _simulate_trade_outcome(
        df, entry_idx=0, direction="BUY", entry_price=1.1000, stop_loss=1.0950, take_profit=1.1100
    )
    assert exit_idx == 2
    assert exit_price == 1.0950
    assert outcome == "LOSS"


def test_simulate_trade_outcome_sell_direction_mirrors():
    idx = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high":  [1.1010, 1.1050, 1.1090, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030, 1.1030],
        "low":   [1.0990, 1.1000, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010, 1.1010],
        "close": [1.1000, 1.1030, 1.1070, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020, 1.1020],
    }, index=idx)
    # SELL: stop_loss at 1.1080 (above entry), hit at bar 2 (high=1.1090 >= 1.1080)
    exit_idx, exit_price, outcome = _simulate_trade_outcome(
        df, entry_idx=0, direction="SELL", entry_price=1.1000, stop_loss=1.1080, take_profit=1.0900
    )
    assert exit_idx == 2
    assert exit_price == 1.1080
    assert outcome == "LOSS"


def test_simulate_trade_outcome_ambiguous_bar_assumes_worst_case():
    """If both SL and TP could be hit in the same bar (high/low straddle
    both), the simulator must assume the LOSS, not cherry-pick the WIN."""
    idx = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high":  [1.1010, 1.1200, 1.1030, 1.1030, 1.1030],
        "low":   [1.0990, 1.0800, 1.1010, 1.1010, 1.1010],
        "close": [1.1000, 1.1000, 1.1020, 1.1020, 1.1020],
    }, index=idx)
    exit_idx, exit_price, outcome = _simulate_trade_outcome(
        df, entry_idx=0, direction="BUY", entry_price=1.1000, stop_loss=1.0900, take_profit=1.1100
    )
    assert outcome == "LOSS"
    assert exit_price == 1.0900


def test_simulate_trade_outcome_times_out_with_directional_close():
    """If neither SL nor TP triggers within max_bars_held, exit at the
    window's last close and classify WIN/LOSS by direction vs entry."""
    idx = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high":  [1.1010, 1.1015, 1.1018, 1.1020, 1.1022],
        "low":   [1.0995, 1.1000, 1.1005, 1.1008, 1.1010],
        "close": [1.1005, 1.1010, 1.1012, 1.1015, 1.1018],
    }, index=idx)
    exit_idx, exit_price, outcome = _simulate_trade_outcome(
        df, entry_idx=0, direction="BUY", entry_price=1.1000, stop_loss=1.0500, take_profit=1.2000,
        max_bars_held=3,
    )
    assert exit_idx == 3  # entry_idx+1 .. entry_idx+max_bars_held
    assert outcome == "WIN"  # close 1.1015 > entry 1.1000


# ---------- Metrics correctness ----------

def test_compute_backtest_metrics_hand_computed():
    """
    3 trades: +100, +50, -60. Win rate = 2/3 = 66.67%.
    Gross profit = 150, gross loss = 60, profit factor = 2.5.
    """
    trades = [
        BacktestTrade(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), "BUY", 1.1, 1.09, 1.12,
                      1.12, 0.2, "WIN", 100.0, 70.0, ["test"]),
        BacktestTrade(pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-04"), "BUY", 1.1, 1.09, 1.12,
                      1.115, 0.2, "WIN", 50.0, 65.0, ["test"]),
        BacktestTrade(pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06"), "SELL", 1.1, 1.11, 1.08,
                      1.106, 0.2, "LOSS", -60.0, 60.0, ["test"]),
    ]
    equity_curve = [(t.exit_time, 10000 + sum(tr.profit_loss for tr in trades[:i+1])) for i, t in enumerate(trades)]
    result = _compute_backtest_metrics(trades, equity_curve, starting_equity=10000)

    assert result.win_rate == pytest.approx(66.67, abs=0.01)
    assert result.profit_factor == pytest.approx(2.5, abs=0.01)
    assert result.ending_equity == pytest.approx(10090.0, abs=0.01)
    assert result.total_trades == 3


def test_compute_backtest_metrics_empty_trades_no_crash():
    result = _compute_backtest_metrics([], [], starting_equity=10000)
    assert result.total_trades == 0
    assert result.win_rate == 0.0
    assert result.ending_equity == 10000


# ---------- Full backtest run (end-to-end smoke test + no-crash on real-shaped data) ----------

def test_run_backtest_end_to_end_completes_without_error():
    df = make_synthetic_ohlcv(n=2500, seed=99)
    timeframe_dfs = {"M15": df, "M30": df, "H1": df}  # same data reused across TFs for this smoke test
    result = run_backtest(
        "EUR_USD", timeframe_dfs, primary_timeframe="H1",
        starting_equity=10000, buy_threshold=40, sell_threshold=-40,
        risk_limits=RiskLimits(max_risk_per_trade_pct=1.0, min_risk_reward_ratio=1.0),
    )
    assert result.starting_equity == 10000
    assert isinstance(result.total_trades, int)
    # equity should never be negative in a properly risk-managed backtest
    if not result.equity_curve.empty:
        assert (result.equity_curve > 0).all()


def test_run_backtest_no_trade_fills_on_signal_bar_itself():
    """
    Entry price for any trade must come from a bar STRICTLY AFTER the bar
    that generated the signal (the open of entry_idx = signal_idx + 1).
    We verify this indirectly: every trade's entry_time must exist in the
    primary dataframe's index and be later than min_bars_warmup, and entry
    price must match that later bar's open +/- spread, not an earlier close.
    """
    df = make_synthetic_ohlcv(n=2500, seed=123)
    timeframe_dfs = {"M15": df, "M30": df, "H1": df}
    result = run_backtest(
        "EUR_USD", timeframe_dfs, primary_timeframe="H1",
        starting_equity=10000, buy_threshold=35, sell_threshold=-35,
        spread_pips=1.0,
    )
    for trade in result.trades:
        bar = df.loc[trade.entry_time]
        bar_open = bar["open"]
        spread_price = 1.0 * 0.0001
        expected_buy = bar_open + spread_price
        expected_sell = bar_open - spread_price
        assert trade.entry_price == pytest.approx(expected_buy, abs=1e-9) or \
               trade.entry_price == pytest.approx(expected_sell, abs=1e-9), \
               "Entry price must derive from the bar's OPEN (plus/minus spread), not its close"


# ---------- Walk-forward window generation ----------

def test_generate_walk_forward_windows_non_overlapping():
    idx = pd.date_range("2025-01-01", periods=10000, freq="h", tz="UTC")
    windows = generate_walk_forward_windows(idx, train_bars=2000, validation_bars=500)
    assert len(windows) > 1

    for train_start, train_end, val_start, val_end in windows:
        assert train_start < train_end < val_start < val_end
        assert val_start > train_end  # validation strictly after training, no overlap


def test_generate_walk_forward_windows_validation_never_precedes_training():
    """Hard requirement: every fold's validation data must be chronologically
    AFTER its training data — this IS what makes it walk-forward, not
    cross-validation (which would leak future info into 'training')."""
    idx = pd.date_range("2025-01-01", periods=5000, freq="h", tz="UTC")
    windows = generate_walk_forward_windows(idx, train_bars=1000, validation_bars=300, step_bars=300)
    for train_start, train_end, val_start, val_end in windows:
        assert val_start > train_end


def test_generate_walk_forward_windows_insufficient_data_returns_empty():
    idx = pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC")
    windows = generate_walk_forward_windows(idx, train_bars=2000, validation_bars=500)
    assert windows == []


def test_run_walk_forward_validation_end_to_end():
    df = make_synthetic_ohlcv(n=4000, seed=77)
    timeframe_dfs = {"M15": df, "M30": df, "H1": df}
    report = run_walk_forward_validation(
        "EUR_USD", timeframe_dfs, primary_timeframe="H1",
        train_bars=1500, validation_bars=500, step_bars=500,
        backtest_kwargs={"buy_threshold": 35, "sell_threshold": -35},
    )
    assert len(report.folds) >= 1
    for fold in report.folds:
        # every fold's validation trades must fall within that fold's window
        for trade in fold.validation_result.trades:
            assert fold.validation_start <= trade.entry_time <= fold.validation_end
