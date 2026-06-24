"""
Trade memory system. Per spec: "No trade should ever be discarded." This
module is the single write/read path for the `trades` table — every other
module (execution, backtester-to-live bridge, learning agent) goes through
here rather than touching SQLAlchemy directly, so the "never discard a
trade" guarantee lives in one place and can't be silently bypassed.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from decimal import Decimal

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Trade, Signal, PostTradeAnalysis, RewardLog
from app.core.json_safety import dict_to_json_safe


class TradeRepository:
    """
    All methods are async (matching the app's async DB session) and take an
    AsyncSession explicitly rather than opening their own — keeps transaction
    boundaries controlled by the caller (e.g. one transaction per trade
    open+risk-check, not auto-committing mid-operation).
    """

    @staticmethod
    async def record_trade_open(
        session: AsyncSession,
        instrument: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: Optional[float],
        lot_size: float,
        risk_amount: float,
        risk_pct: float,
        entry_time: datetime,
        signal_id: Optional[int] = None,
        confidence_score: Optional[float] = None,
        market_regime: Optional[str] = None,
        session_label: Optional[str] = None,
        news_sentiment_score: Optional[float] = None,
        broker: str = "CAPITAL_COM",
        broker_order_id: Optional[str] = None,
        is_paper: bool = True,
    ) -> int:
        """Inserts a new OPEN trade row. Returns the new trade's id."""
        trade = Trade(
            signal_id=signal_id,
            instrument=instrument,
            direction=direction,
            entry_price=Decimal(str(entry_price)),
            stop_loss=Decimal(str(stop_loss)),
            take_profit=Decimal(str(take_profit)) if take_profit is not None else None,
            lot_size=Decimal(str(lot_size)),
            risk_amount=Decimal(str(risk_amount)),
            risk_pct=risk_pct,
            entry_time=entry_time,
            outcome="OPEN",
            confidence_score=confidence_score,
            market_regime=market_regime,
            session=session_label,
            news_sentiment_score=news_sentiment_score,
            broker=broker,
            broker_order_id=broker_order_id,
            is_paper=is_paper,
        )
        session.add(trade)
        await session.flush()  # populate trade.id without committing the outer transaction
        return trade.id

    @staticmethod
    async def record_trade_close(
        session: AsyncSession,
        trade_id: int,
        exit_price: float,
        exit_time: datetime,
        profit_loss: float,
        profit_loss_pips: float,
        screenshot_path: Optional[str] = None,
    ) -> None:
        """
        Closes a trade. outcome is derived from profit_loss sign here rather
        than trusted from the caller, since "did this trade actually make
        money" should be computed from the number, not asserted.
        """
        outcome = "WIN" if profit_loss > 0 else ("LOSS" if profit_loss < 0 else "BREAKEVEN")

        stmt = (
            update(Trade)
            .where(Trade.id == trade_id)
            .values(
                exit_price=Decimal(str(exit_price)),
                exit_time=exit_time,
                profit_loss=Decimal(str(profit_loss)),
                profit_loss_pips=profit_loss_pips,
                outcome=outcome,
                screenshot_path=screenshot_path,
                updated_at=datetime.now(timezone.utc),
            )
        )
        await session.execute(stmt)
        await session.flush()

    @staticmethod
    async def get_trade(session: AsyncSession, trade_id: int) -> Optional[Trade]:
        result = await session.execute(select(Trade).where(Trade.id == trade_id))
        return result.scalar_one_or_none()

    @staticmethod
    async def get_recent_closed_trades(
        session: AsyncSession, limit: int = 100, instrument: Optional[str] = None,
    ) -> list:
        """Returns most-recent-first. Used by the Learning Agent for
        condition-performance analysis and retraining triggers."""
        query = select(Trade).where(Trade.outcome.in_(["WIN", "LOSS", "BREAKEVEN"]))
        if instrument:
            query = query.where(Trade.instrument == instrument)
        query = query.order_by(Trade.exit_time.desc()).limit(limit)
        result = await session.execute(query)
        return list(result.scalars().all())

    @staticmethod
    async def get_open_trades(session: AsyncSession, instrument: Optional[str] = None) -> list:
        query = select(Trade).where(Trade.outcome == "OPEN")
        if instrument:
            query = query.where(Trade.instrument == instrument)
        result = await session.execute(query)
        return list(result.scalars().all())

    @staticmethod
    async def count_open_positions(session: AsyncSession) -> int:
        """Used by RiskManager.approve_trade's max_open_positions check —
        the live system queries actual DB state, never an in-memory counter
        that could drift from reality after a crash/restart."""
        open_trades = await TradeRepository.get_open_trades(session)
        return len(open_trades)

    @staticmethod
    async def get_exposure_pct_by_instrument(session: AsyncSession) -> dict:
        """Sums risk_pct of all currently open trades, grouped by instrument
        — feeds RiskManager's per-instrument concentration check."""
        open_trades = await TradeRepository.get_open_trades(session)
        exposure = {}
        for trade in open_trades:
            exposure[trade.instrument] = exposure.get(trade.instrument, 0.0) + float(trade.risk_pct)
        return exposure

    @staticmethod
    async def record_reward(
        session: AsyncSession, trade_id: int, reward: float, state_features: dict, action_taken: str,
    ) -> None:
        """
        Per REINFORCEMENT_LEARNING spec: stores reward history for every
        completed trade. Never overwrites — append-only like everything else here.

        state_features is run through dict_to_json_safe() because this same
        bug (numpy.int64/float64 values from a pandas row crashing JSON
        serialization) has already hit two other JSON columns in this
        project once real market data — not test fixtures — flowed through
        them. If a caller ever builds state_features from indicator values
        read off a pandas row (which is the realistic way to call this),
        this guards against the exact same crash recurring here.
        """
        entry = RewardLog(
            trade_id=trade_id, reward=reward,
            state_features=dict_to_json_safe(state_features), action_taken=action_taken,
        )
        session.add(entry)
        await session.flush()

    @staticmethod
    async def record_post_trade_analysis(
        session: AsyncSession, trade_id: int, correct_factors: list, incorrect_factors: list,
        summary: str, lessons: list, news_impact: Optional[str] = None,
    ) -> None:
        analysis = PostTradeAnalysis(
            trade_id=trade_id, correct_factors=correct_factors, incorrect_factors=incorrect_factors,
            summary=summary, lessons=lessons, news_impact=news_impact,
        )
        session.add(analysis)
        await session.flush()
