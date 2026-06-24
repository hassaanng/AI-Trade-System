"""
Backtesting engine. Simulates the signal engine + risk manager over historical
data bar-by-bar, never letting a bar's decision see future bars' data.

Key anti-overfitting design choices:
- Indicators are computed ONCE on the full historical DataFrame (since they're
  already proven lookahead-safe — see test_indicators.py), then the backtest
  loop only ever reads rows up to and including the current bar index. This
  mirrors exactly how the live system will behave: indicators recompute on
  each new candle close, using only data available at that moment.
- Entries fill at the NEXT bar's open after a signal fires on the current
  bar's close — not at the current bar's close itself. Filling at the same
  bar you generated the signal from is a classic backtest cheat that inflates
  results because in live trading you can't react instantaneously.
- Stop loss / take profit are checked using the bar's high/low, not just
  close, so a wick through the stop is honored.
- Spread/slippage are modeled explicitly rather than assumed away.
"""
from dataclasses import dataclass, field
from typing import Optional, Literal, Callable
import pandas as pd
import numpy as np

from app.signals.engine import generate_signal, TimeframeData, Signal
from app.risk.manager import RiskManager, AccountState, RiskLimits
from app.risk.stop_loss import calculate_atr_stop_take_profit


@dataclass
class BacktestTrade:
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: Optional[float]
    lot_size: float
    outcome: Optional[str]  # WIN, LOSS, OPEN
    profit_loss: Optional[float]
    confidence_score: float
    signal_reasons: list


@dataclass
class BacktestResult:
    trades: list  # list[BacktestTrade]
    equity_curve: pd.Series
    starting_equity: float
    ending_equity: float
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown_pct: float
    expectancy: float
    recovery_factor: float
    total_trades: int


def _simulate_trade_outcome(
    df: pd.DataFrame, entry_idx: int, direction: str, entry_price: float,
    stop_loss: float, take_profit: float, max_bars_held: int = 200,
) -> tuple:
    """
    Walk forward bar-by-bar from entry_idx+1 checking high/low against
    stop/target. Returns (exit_idx, exit_price, outcome).
    If neither hit within max_bars_held, exits at the last available close
    (so backtests don't have phantom forever-open trades).

    Performance note: this loop is called once per simulated trade and can
    iterate up to max_bars_held times per call. Using df["high"].iloc[i]
    inside the loop re-pays pandas' full scalar-indexing overhead (column
    lookup + tz-aware DatetimeIndex machinery) on every single bar — across
    a backtest with thousands of trades this becomes the dominant cost by
    orders of magnitude. Extracting to raw numpy arrays once, before the
    loop, avoids that entirely.
    """
    n = len(df)
    end_idx = min(entry_idx + 1 + max_bars_held, n)

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    for i in range(entry_idx + 1, end_idx):
        bar_high = highs[i]
        bar_low = lows[i]

        if direction == "BUY":
            hit_sl = bar_low <= stop_loss
            hit_tp = bar_high >= take_profit
            # if both could have been hit in the same bar (gap/spike), assume
            # the worse outcome for the trader — conservative, not optimistic
            if hit_sl and hit_tp:
                return i, stop_loss, "LOSS"
            if hit_sl:
                return i, stop_loss, "LOSS"
            if hit_tp:
                return i, take_profit, "WIN"
        else:  # SELL
            hit_sl = bar_high >= stop_loss
            hit_tp = bar_low <= take_profit
            if hit_sl and hit_tp:
                return i, stop_loss, "LOSS"
            if hit_sl:
                return i, stop_loss, "LOSS"
            if hit_tp:
                return i, take_profit, "WIN"

    # no exit triggered within the window — close at last available bar
    last_idx = end_idx - 1
    last_close = closes[last_idx]
    if direction == "BUY":
        outcome = "WIN" if last_close > entry_price else "LOSS"
    else:
        outcome = "WIN" if last_close < entry_price else "LOSS"
    return last_idx, last_close, outcome


def run_backtest(
    instrument: str,
    timeframe_dfs: dict,  # {"M15": df_with_indicators, "M30": ..., "H1": ...}
    primary_timeframe: str,  # the timeframe whose bars drive the simulation loop
    starting_equity: float = 10000.0,
    buy_threshold: float = 60.0,
    sell_threshold: float = -60.0,
    timeframe_weights: Optional[dict] = None,
    risk_limits: Optional[RiskLimits] = None,
    spread_pips: float = 1.5,
    atr_stop_multiplier: float = 1.5,
    atr_reward_multiplier: float = 2.25,
    pip_value_per_lot: float = 10.0,
    min_bars_warmup: int = 210,  # enough for EMA200 to be valid
) -> BacktestResult:
    """
    Drives the simulation off `primary_timeframe`'s bars. At each primary bar,
    builds the multi-timeframe view using ONLY data up to that bar's
    timestamp on every timeframe (no peeking into other timeframes' future
    either), generates a signal, and if actionable, simulates entry at the
    NEXT primary bar's open.
    """
    from app.risk.manager import get_pip_size

    primary_df = timeframe_dfs[primary_timeframe]
    risk_manager = RiskManager(risk_limits or RiskLimits())

    equity = starting_equity
    peak_equity = starting_equity
    daily_start_equity = starting_equity
    equity_curve = []
    trades = []

    pip_size = get_pip_size(instrument)
    spread_price = spread_pips * pip_size

    n = len(primary_df)
    i = min_bars_warmup
    open_trade = None  # at most one open trade at a time in this simplified backtester

    # Pre-sort each timeframe's index once. Using index.searchsorted per bar
    # (O(log n)) instead of `df[df.index <= current_time]` (O(n) boolean scan
    # over the whole frame, repeated every bar) is what keeps the backtest
    # loop itself near-linear instead of quadratic in the number of bars.
    tf_indexes = {tf_name: tf_df.index for tf_name, tf_df in timeframe_dfs.items()}

    while i < n - 1:
        current_time = primary_df.index[i]

        # If a trade is open, skip signal generation until it resolves
        # (this loop processes trades sequentially; the live system's
        # concurrent-position handling lives in the risk manager's
        # max_open_positions check, exercised separately in execution tests)
        if open_trade is not None:
            i = open_trade["exit_idx"] + 1
            open_trade = None
            continue

        # Build multi-timeframe view truncated to current_time on every TF —
        # this is the critical no-lookahead step for the MTF signal itself.
        tf_data = []
        valid = True
        for tf_name in timeframe_dfs:
            tf_df = timeframe_dfs[tf_name]
            idx = tf_indexes[tf_name]
            # rightmost position where idx[pos] <= current_time
            pos = idx.searchsorted(current_time, side="right")
            truncated = tf_df.iloc[:pos]
            if len(truncated) < min_bars_warmup:
                valid = False
                break
            tf_data.append(TimeframeData(tf_name, truncated))

        if not valid:
            i += 1
            continue

        signal = generate_signal(
            instrument, tf_data, buy_threshold=buy_threshold,
            sell_threshold=sell_threshold, timeframe_weights=timeframe_weights,
        )

        if signal.signal_type == "HOLD":
            i += 1
            continue

        # Fill at NEXT bar's open, not this bar's close (no same-bar lookahead fill)
        entry_idx = i + 1
        entry_open = primary_df["open"].iloc[entry_idx]
        direction = signal.signal_type

        # apply spread cost to entry price (buyer pays the ask, seller hits the bid)
        entry_price = entry_open + spread_price if direction == "BUY" else entry_open - spread_price

        atr = primary_df["atr_14"].iloc[i]
        if pd.isna(atr) or atr <= 0:
            i += 1
            continue

        levels = calculate_atr_stop_take_profit(
            entry_price, atr, direction, atr_stop_multiplier, atr_reward_multiplier
        )

        account = AccountState(balance=equity, equity=equity, daily_starting_equity=daily_start_equity,
                                peak_equity=peak_equity)
        approval = risk_manager.approve_trade(
            account, instrument, entry_price, levels.stop_loss, levels.take_profit, direction,
            pip_value_per_lot=pip_value_per_lot,
        )

        if not approval.approved:
            i += 1
            continue

        exit_idx, exit_price, outcome = _simulate_trade_outcome(
            primary_df, entry_idx, direction, entry_price, levels.stop_loss, levels.take_profit,
        )

        # compute P&L in account currency
        price_diff = (exit_price - entry_price) if direction == "BUY" else (entry_price - exit_price)
        pips = price_diff / pip_size
        profit_loss = pips * pip_value_per_lot * approval.lot_size

        equity += profit_loss
        peak_equity = max(peak_equity, equity)

        trades.append(BacktestTrade(
            entry_time=primary_df.index[entry_idx],
            exit_time=primary_df.index[exit_idx],
            direction=direction,
            entry_price=entry_price,
            stop_loss=levels.stop_loss,
            take_profit=levels.take_profit,
            exit_price=exit_price,
            lot_size=approval.lot_size,
            outcome=outcome,
            profit_loss=round(profit_loss, 2),
            confidence_score=signal.confidence_score,
            signal_reasons=[r.factor for r in signal.reasons],
        ))

        equity_curve.append((primary_df.index[exit_idx], equity))
        open_trade = {"exit_idx": exit_idx}
        i += 1

    return _compute_backtest_metrics(trades, equity_curve, starting_equity)


def _compute_backtest_metrics(trades: list, equity_curve: list, starting_equity: float) -> BacktestResult:
    if not trades:
        return BacktestResult(
            trades=[], equity_curve=pd.Series(dtype=float), starting_equity=starting_equity,
            ending_equity=starting_equity, win_rate=0.0, profit_factor=0.0, sharpe_ratio=0.0,
            max_drawdown_pct=0.0, expectancy=0.0, recovery_factor=0.0, total_trades=0,
        )

    wins = [t for t in trades if t.outcome == "WIN"]
    losses = [t for t in trades if t.outcome == "LOSS"]

    win_rate = len(wins) / len(trades) * 100 if trades else 0.0
    gross_profit = sum(t.profit_loss for t in wins if t.profit_loss > 0)
    gross_loss = abs(sum(t.profit_loss for t in losses if t.profit_loss < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    ending_equity = starting_equity + sum(t.profit_loss for t in trades)

    equity_series = pd.Series([e for _, e in equity_curve], index=[t for t, _ in equity_curve]) \
        if equity_curve else pd.Series([starting_equity])

    returns = equity_series.pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if len(returns) > 1 and returns.std() > 0 else 0.0

    running_peak = equity_series.cummax()
    drawdown = (running_peak - equity_series) / running_peak.replace(0, np.nan) * 100
    max_dd = drawdown.max() if not drawdown.empty else 0.0
    max_dd = 0.0 if pd.isna(max_dd) else max_dd

    avg_win = (gross_profit / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)

    total_pnl = ending_equity - starting_equity
    recovery_factor = (total_pnl / (max_dd / 100 * starting_equity)) if max_dd > 0 else float("inf") if total_pnl > 0 else 0.0

    return BacktestResult(
        trades=trades, equity_curve=equity_series, starting_equity=starting_equity,
        ending_equity=round(ending_equity, 2), win_rate=round(win_rate, 2),
        profit_factor=round(profit_factor, 3) if profit_factor != float("inf") else profit_factor,
        sharpe_ratio=round(float(sharpe), 3), max_drawdown_pct=round(float(max_dd), 2),
        expectancy=round(expectancy, 2),
        recovery_factor=round(recovery_factor, 3) if recovery_factor != float("inf") else recovery_factor,
        total_trades=len(trades),
    )
