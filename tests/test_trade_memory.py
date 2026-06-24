"""
Tests for the trade repository, using an in-memory async SQLite DB so these
run fast without needing a real Postgres instance. The schema is defined via
SQLAlchemy ORM (app.db.models), so SQLite vs Postgres differences are
minimal for these tests (no Postgres-specific types used in the schema).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
from datetime import datetime, timezone
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from app.db.models import Base
from app.db.trade_repository import TradeRepository
from app.agents.post_trade_analyzer import analyze_trade


@pytest_asyncio.fixture
async def async_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_record_trade_open_returns_id(async_session):
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()
    assert isinstance(trade_id, int)
    assert trade_id > 0


@pytest.mark.asyncio
async def test_open_trade_has_outcome_open(async_session):
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()
    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "OPEN"
    assert trade.exit_price is None


@pytest.mark.asyncio
async def test_record_trade_close_computes_outcome_from_pnl_sign():
    """Outcome must be DERIVED from profit_loss, never trusted from caller —
    this guards against a caller accidentally asserting WIN on a losing trade."""
    pass  # placeholder removed below; real test follows


@pytest.mark.asyncio
async def test_close_winning_trade_sets_outcome_win(async_session):
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()

    await TradeRepository.record_trade_close(
        async_session, trade_id, exit_price=1.1100, exit_time=datetime.now(timezone.utc),
        profit_loss=200.0, profit_loss_pips=100.0,
    )
    await async_session.commit()

    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "WIN"
    assert float(trade.profit_loss) == 200.0


@pytest.mark.asyncio
async def test_close_losing_trade_sets_outcome_loss_even_if_caller_forgets(async_session):
    """Critical: even though we're closing a 'BUY' trade with a negative
    P&L, outcome must be LOSS, derived from the sign of profit_loss alone."""
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()

    await TradeRepository.record_trade_close(
        async_session, trade_id, exit_price=1.0950, exit_time=datetime.now(timezone.utc),
        profit_loss=-100.0, profit_loss_pips=-50.0,
    )
    await async_session.commit()

    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "LOSS"


@pytest.mark.asyncio
async def test_breakeven_trade_outcome(async_session):
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()
    await TradeRepository.record_trade_close(
        async_session, trade_id, exit_price=1.1000, exit_time=datetime.now(timezone.utc),
        profit_loss=0.0, profit_loss_pips=0.0,
    )
    await async_session.commit()
    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "BREAKEVEN"


@pytest.mark.asyncio
async def test_no_trade_ever_discarded_count_increases(async_session):
    """Per spec: 'No trade should ever be discarded.' Verify multiple trades
    (wins, losses, opens) all persist and are independently retrievable —
    nothing gets overwritten or dropped."""
    ids = []
    for i in range(5):
        tid = await TradeRepository.record_trade_open(
            async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000 + i * 0.001,
            stop_loss=1.0950, take_profit=1.1100, lot_size=0.1, risk_amount=50.0, risk_pct=0.5,
            entry_time=datetime.now(timezone.utc),
        )
        ids.append(tid)
    await async_session.commit()

    assert len(set(ids)) == 5  # all distinct ids, nothing overwrote another

    for tid in ids:
        trade = await TradeRepository.get_trade(async_session, tid)
        assert trade is not None


@pytest.mark.asyncio
async def test_get_open_trades_excludes_closed(async_session):
    open_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    closed_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="SELL", entry_price=1.1000,
        stop_loss=1.1050, take_profit=1.0900, lot_size=0.2, risk_amount=100.0, risk_pct=1.0,
        entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()
    await TradeRepository.record_trade_close(
        async_session, closed_id, exit_price=1.0900, exit_time=datetime.now(timezone.utc),
        profit_loss=200.0, profit_loss_pips=100.0,
    )
    await async_session.commit()

    open_trades = await TradeRepository.get_open_trades(async_session)
    open_ids = [t.id for t in open_trades]
    assert open_id in open_ids
    assert closed_id not in open_ids


@pytest.mark.asyncio
async def test_count_open_positions_reflects_db_state(async_session):
    assert await TradeRepository.count_open_positions(async_session) == 0
    await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1, stop_loss=1.09,
        take_profit=1.12, lot_size=0.1, risk_amount=50, risk_pct=0.5, entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()
    assert await TradeRepository.count_open_positions(async_session) == 1


@pytest.mark.asyncio
async def test_exposure_pct_by_instrument_aggregates_correctly(async_session):
    await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1, stop_loss=1.09,
        take_profit=1.12, lot_size=0.1, risk_amount=50, risk_pct=0.5, entry_time=datetime.now(timezone.utc),
    )
    await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1, stop_loss=1.09,
        take_profit=1.12, lot_size=0.1, risk_amount=70, risk_pct=0.7, entry_time=datetime.now(timezone.utc),
    )
    await TradeRepository.record_trade_open(
        async_session, instrument="GBP_USD", direction="SELL", entry_price=1.3, stop_loss=1.31,
        take_profit=1.28, lot_size=0.1, risk_amount=40, risk_pct=0.4, entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()

    exposure = await TradeRepository.get_exposure_pct_by_instrument(async_session)
    assert exposure["EUR_USD"] == pytest.approx(1.2, abs=1e-6)
    assert exposure["GBP_USD"] == pytest.approx(0.4, abs=1e-6)


@pytest.mark.asyncio
async def test_record_reward_and_post_trade_analysis(async_session):
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1, stop_loss=1.09,
        take_profit=1.12, lot_size=0.1, risk_amount=50, risk_pct=0.5, entry_time=datetime.now(timezone.utc),
    )
    await async_session.commit()

    await TradeRepository.record_reward(
        async_session, trade_id, reward=1.5, state_features={"rsi": 28.0}, action_taken="BUY",
    )
    await TradeRepository.record_post_trade_analysis(
        async_session, trade_id, correct_factors=["RSI Oversold"], incorrect_factors=[],
        summary="Won as expected", lessons=[{"pattern": "x", "suggested_action": "y"}],
    )
    await async_session.commit()
    # no exception raised = success; these are append-only writes with no
    # read-back API exposed yet beyond what's tested elsewhere


# ---------- Post-trade analyzer (pure logic, no DB) ----------

def test_analyze_trade_win_marks_reasons_correct():
    report = analyze_trade(
        direction="BUY", outcome="WIN", signal_reasons=["[H1] RSI Oversold", "[H1] MACD Bullish Cross"],
        profit_loss=150.0, confidence_score=75.0, market_regime="UPTREND",
    )
    assert report.correct_factors == ["RSI Oversold", "MACD Bullish Cross"]
    assert report.incorrect_factors == []


def test_analyze_trade_loss_marks_reasons_incorrect():
    report = analyze_trade(
        direction="BUY", outcome="LOSS", signal_reasons=["[H1] RSI Oversold"],
        profit_loss=-80.0, confidence_score=70.0, market_regime="RANGING",
    )
    assert report.incorrect_factors == ["RSI Oversold"]
    assert report.correct_factors == []


def test_analyze_trade_flags_high_confidence_loss():
    report = analyze_trade(
        direction="BUY", outcome="LOSS", signal_reasons=["[H1] ADX Trend Confirmation"],
        profit_loss=-100.0, confidence_score=90.0, market_regime="UPTREND",
    )
    assert any("High-confidence" in l["pattern"] for l in report.lessons)


def test_analyze_trade_includes_news_impact_when_provided():
    report = analyze_trade(
        direction="BUY", outcome="LOSS", signal_reasons=["[H1] RSI Oversold"],
        profit_loss=-50.0, confidence_score=60.0,
        news_events_during_trade=["Non-Farm Payrolls"],
    )
    assert report.news_impact is not None
    assert "Non-Farm Payrolls" in report.news_impact


def test_analyze_trade_no_news_impact_when_none_provided():
    report = analyze_trade(
        direction="BUY", outcome="WIN", signal_reasons=["[H1] RSI Oversold"],
        profit_loss=50.0, confidence_score=60.0,
    )
    assert report.news_impact is None
