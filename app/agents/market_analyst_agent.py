"""
AI Market Analyst Agent. Per spec: chart analysis, indicator analysis,
regime analysis, signal generation — orchestrates the already-built engines
into one coherent "what does the market look like right now" view.
"""
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd

from app.signals.engine import generate_signal, TimeframeData, Signal
from app.regime.detector import classify_regime, RegimeClassification
from app.regime.adaptive_strategy import get_strategy_adjustment, StrategyAdjustment
from app.fibonacci.engine import detect_active_swing, FibSwing
from app.indicators.aggregator import get_support_resistance


@dataclass
class MarketAnalysis:
    instrument: str
    timestamp: pd.Timestamp
    regime: RegimeClassification
    strategy_adjustment: StrategyAdjustment
    signal: Signal
    active_fib_swing: Optional[FibSwing]
    support_resistance: dict
    summary: str = field(default="")


class MarketAnalystAgent:
    def __init__(self, primary_timeframe: str = "H1"):
        self.primary_timeframe = primary_timeframe

    def analyze(
        self,
        instrument: str,
        timeframe_dfs: dict,  # {"M15": df_with_indicators, "M30": ..., "H1": ...}
        require_mtf_agreement: bool = True,
    ) -> MarketAnalysis:
        """
        timeframe_dfs values must already have indicators computed
        (app.indicators.aggregator.compute_all_indicators). This agent does
        not recompute indicators — it composes already-tested engines.
        """
        primary_df = timeframe_dfs[self.primary_timeframe]
        if primary_df.empty:
            raise ValueError(f"No data available for primary timeframe {self.primary_timeframe}")

        regime = classify_regime(primary_df)
        adjustment = get_strategy_adjustment(regime.regime, regime.volatility_percentile)

        tf_data = [TimeframeData(tf_name, df) for tf_name, df in timeframe_dfs.items() if not df.empty]
        signal = generate_signal(
            instrument, tf_data,
            buy_threshold=adjustment.buy_threshold,
            sell_threshold=adjustment.sell_threshold,
            require_mtf_agreement=adjustment.require_mtf_agreement if require_mtf_agreement else False,
        )

        fib_swing = detect_active_swing(primary_df, lookback_confirmation=2)
        sr_levels = get_support_resistance(primary_df)

        summary = self._build_summary(instrument, regime, adjustment, signal, fib_swing)

        return MarketAnalysis(
            instrument=instrument,
            timestamp=pd.Timestamp.now("UTC"),
            regime=regime,
            strategy_adjustment=adjustment,
            signal=signal,
            active_fib_swing=fib_swing,
            support_resistance=sr_levels,
            summary=summary,
        )

    @staticmethod
    def _build_summary(instrument, regime, adjustment, signal, fib_swing) -> str:
        parts = [
            f"{instrument}: {regime.regime} (ADX {regime.adx:.1f}, "
            f"volatility {regime.volatility_percentile:.0f}th percentile).",
            f"Strategy mode: {adjustment.notes}.",
        ]
        if signal.signal_type != "HOLD":
            top_reasons = ", ".join(r.factor for r in signal.reasons[:3])
            parts.append(
                f"Signal: {signal.signal_type} at {signal.confidence_score:.1f}% confidence "
                f"({top_reasons})."
            )
        else:
            parts.append("Signal: HOLD — no actionable setup or timeframes disagree.")

        if fib_swing is not None:
            parts.append(
                f"Active Fibonacci swing: {fib_swing.direction} from "
                f"{fib_swing.swing_low_price:.5f} to {fib_swing.swing_high_price:.5f}."
            )

        return " ".join(parts)
