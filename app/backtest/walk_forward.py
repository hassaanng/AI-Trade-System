"""
Walk-forward validation. MANDATORY per spec — naive single-pass backtesting
is banned because it lets a strategy/model "see" the whole history at once
when tuning, which silently fits noise.

Pattern: roll a [train][validate] window forward through history in fixed
steps. The strategy/model is only ever tuned on the train slice; performance
is judged on the validate slice it never touched. Repeat across many folds,
then look at the *distribution* of out-of-sample results, not a single number.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import pandas as pd
import numpy as np

from app.backtest.engine import run_backtest, BacktestResult


@dataclass
class WalkForwardFold:
    fold_number: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    train_result: Optional[BacktestResult]
    validation_result: BacktestResult


@dataclass
class WalkForwardReport:
    folds: list  # list[WalkForwardFold]
    avg_validation_win_rate: float
    avg_validation_profit_factor: float
    avg_validation_sharpe: float
    win_rate_std_dev: float  # high std dev across folds = unstable strategy, red flag
    pct_profitable_folds: float
    worst_fold_drawdown: float


def generate_walk_forward_windows(
    full_index: pd.DatetimeIndex,
    train_bars: int,
    validation_bars: int,
    step_bars: Optional[int] = None,
) -> list:
    """
    Returns list of (train_start, train_end, val_start, val_end) timestamp
    tuples. step_bars defaults to validation_bars (i.e. non-overlapping,
    sequential validation windows — the standard anchored or rolling
    walk-forward setup).
    """
    step_bars = step_bars or validation_bars
    windows = []
    n = len(full_index)

    start_pos = 0
    while True:
        train_end_pos = start_pos + train_bars
        val_end_pos = train_end_pos + validation_bars
        if val_end_pos > n:
            break

        windows.append((
            full_index[start_pos],
            full_index[train_end_pos - 1],
            full_index[train_end_pos],
            full_index[val_end_pos - 1],
        ))
        start_pos += step_bars

    return windows


def run_walk_forward_validation(
    instrument: str,
    timeframe_dfs: dict,
    primary_timeframe: str,
    train_bars: int = 2000,
    validation_bars: int = 500,
    step_bars: Optional[int] = None,
    starting_equity: float = 10000.0,
    backtest_kwargs: Optional[dict] = None,
) -> WalkForwardReport:
    """
    Runs run_backtest() repeatedly over rolling [train|validate] windows.

    NOTE: this scaffolding runs the SAME fixed strategy on both train and
    validation slices, since the rule-based signal engine has no parameters
    being fit to data yet. Once the ML layer (app/ml) is added, this function
    is the place to plug in "fit model on train window, evaluate frozen model
    on validation window" — the windowing logic doesn't change, only what
    happens inside the train slice does.
    """
    backtest_kwargs = backtest_kwargs or {}
    primary_index = timeframe_dfs[primary_timeframe].index

    windows = generate_walk_forward_windows(primary_index, train_bars, validation_bars, step_bars)
    if not windows:
        raise ValueError(
            f"Not enough data for even one walk-forward fold: need at least "
            f"{train_bars + validation_bars} bars, have {len(primary_index)}"
        )

    folds = []
    for fold_num, (train_start, train_end, val_start, val_end) in enumerate(windows, start=1):
        val_tf_dfs = {
            tf: df[(df.index >= val_start) & (df.index <= val_end)]
            for tf, df in timeframe_dfs.items()
        }
        # Include warmup context before val_start so indicators (EMA200 etc.)
        # are valid at the start of the validation window, not freshly cold.
        # We pass the full history up to val_end and let run_backtest's
        # min_bars_warmup handle this naturally via its truncation logic,
        # but we must not let it trade on train-window bars — so we restrict
        # trade-entry consideration to the val window. Simplest correct
        # approach: pass full data up to val_end, but only count trades whose
        # entry_time falls within [val_start, val_end] in the result.
        full_tf_dfs_up_to_val_end = {
            tf: df[df.index <= val_end] for tf, df in timeframe_dfs.items()
        }

        full_result = run_backtest(
            instrument, full_tf_dfs_up_to_val_end, primary_timeframe,
            starting_equity=starting_equity, **backtest_kwargs,
        )

        # filter to only validation-window trades for fair out-of-sample scoring
        val_trades = [t for t in full_result.trades if val_start <= t.entry_time <= val_end]
        from app.backtest.engine import _compute_backtest_metrics
        val_equity_curve = [(t, e) for t, e in zip(
            [t.exit_time for t in val_trades],
            np.cumsum([t.profit_loss for t in val_trades]) + starting_equity
        )]
        validation_result = _compute_backtest_metrics(val_trades, val_equity_curve, starting_equity)

        folds.append(WalkForwardFold(
            fold_number=fold_num, train_start=train_start, train_end=train_end,
            validation_start=val_start, validation_end=val_end,
            train_result=None,  # rule-based engine has nothing to "train" yet
            validation_result=validation_result,
        ))

    win_rates = [f.validation_result.win_rate for f in folds if f.validation_result.total_trades > 0]
    profit_factors = [f.validation_result.profit_factor for f in folds
                       if f.validation_result.total_trades > 0 and f.validation_result.profit_factor != float("inf")]
    sharpes = [f.validation_result.sharpe_ratio for f in folds if f.validation_result.total_trades > 0]
    drawdowns = [f.validation_result.max_drawdown_pct for f in folds]
    profitable_folds = sum(1 for f in folds if f.validation_result.ending_equity > f.validation_result.starting_equity)

    return WalkForwardReport(
        folds=folds,
        avg_validation_win_rate=round(float(np.mean(win_rates)), 2) if win_rates else 0.0,
        avg_validation_profit_factor=round(float(np.mean(profit_factors)), 3) if profit_factors else 0.0,
        avg_validation_sharpe=round(float(np.mean(sharpes)), 3) if sharpes else 0.0,
        win_rate_std_dev=round(float(np.std(win_rates)), 2) if len(win_rates) > 1 else 0.0,
        pct_profitable_folds=round(profitable_folds / len(folds) * 100, 1) if folds else 0.0,
        worst_fold_drawdown=round(float(max(drawdowns)), 2) if drawdowns else 0.0,
    )
