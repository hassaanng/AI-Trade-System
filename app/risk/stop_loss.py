"""
ATR-based stop loss / take profit calculation.
Volatility-adaptive stops are far more robust than fixed-pip stops, since a
fixed 20-pip stop is enormous on a calm day and trivial on a volatile one.
"""
from dataclasses import dataclass
from typing import Literal


@dataclass
class StopTakeProfitLevels:
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    atr_used: float
    stop_distance: float
    reward_distance: float


def calculate_atr_stop_take_profit(
    entry_price: float,
    atr: float,
    direction: Literal["BUY", "SELL"],
    atr_stop_multiplier: float = 1.5,
    atr_reward_multiplier: float = 2.25,  # default keeps R:R at 1.5 by construction
) -> StopTakeProfitLevels:
    """
    stop_distance = ATR * atr_stop_multiplier
    reward_distance = ATR * atr_reward_multiplier
    """
    if atr <= 0:
        raise ValueError("ATR must be positive to size a stop distance")

    stop_distance = atr * atr_stop_multiplier
    reward_distance = atr * atr_reward_multiplier

    if direction == "BUY":
        stop_loss = entry_price - stop_distance
        take_profit = entry_price + reward_distance
    else:  # SELL
        stop_loss = entry_price + stop_distance
        take_profit = entry_price - reward_distance

    rr_ratio = reward_distance / stop_distance if stop_distance > 0 else 0.0

    return StopTakeProfitLevels(
        stop_loss=round(stop_loss, 6),
        take_profit=round(take_profit, 6),
        risk_reward_ratio=round(rr_ratio, 4),
        atr_used=atr,
        stop_distance=round(stop_distance, 6),
        reward_distance=round(reward_distance, 6),
    )
