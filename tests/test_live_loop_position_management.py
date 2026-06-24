"""
Tests for the live-loop position reconciliation logic
(scripts/run_live_loop.py:_reconcile_and_manage_position). This is the
function responsible for closing real positions, so it gets dedicated
coverage with a mocked broker client and a real (in-memory) database.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from app.db.models import Base
from app.db.trade_repository import TradeRepository

# Load scripts/run_live_loop.py directly from disk so this test exercises
# the ACTUAL production file, not a re-implementation of its logic.
_spec = importlib.util.spec_from_file_location(
    "run_live_loop", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "scripts", "run_live_loop.py")
)
run_live_loop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_live_loop)


@pytest_asyncio.fixture
async def async_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        yield session
    await engine.dispose()


def make_mock_capital_client():
    return MagicMock()


@pytest.mark.asyncio
async def test_no_broker_position_and_no_db_trade_does_nothing(async_session):
    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = []

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "BUY")

    capital.close_position.assert_not_called()


@pytest.mark.asyncio
async def test_db_open_trade_but_broker_shows_nothing_reconciles_as_closed(async_session):
    """
    Simulates: the broker's stop-loss or take-profit fired between our last
    cycle and this one, closing the position outside our control. The DB
    must be reconciled to reflect reality, not left showing a phantom open
    trade forever.
    """
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.1, risk_amount=50.0, risk_pct=0.5,
        entry_time=datetime.now(timezone.utc), broker_order_id="deal-abc-123",
    )
    await async_session.commit()

    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = []  # broker shows nothing open

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "SELL")

    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome != "OPEN"
    capital.close_position.assert_not_called()  # nothing to close at the broker — already gone


@pytest.mark.asyncio
async def test_opposing_signal_closes_existing_position(async_session):
    """Core behavior: an open BUY position + a new SELL signal must trigger
    close_position at the broker, and the DB trade must be marked closed."""
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.1, risk_amount=50.0, risk_pct=0.5,
        entry_time=datetime.now(timezone.utc), broker_order_id="deal-abc-123",
    )
    await async_session.commit()

    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = [
        {
            "position": {"dealId": "deal-abc-123", "direction": "BUY", "size": 0.1, "level": 1.1050, "upl": 50.0},
            "market": {"epic": "EURUSD"},
        }
    ]
    capital.close_position.return_value = {"dealReference": "c_close1", "status": "CLOSED"}

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "SELL")

    capital.close_position.assert_called_once_with("deal-abc-123")
    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "WIN"  # upl 50.0 > 0
    assert float(trade.exit_price) == pytest.approx(1.1050)


@pytest.mark.asyncio
async def test_same_direction_signal_does_not_close_position(async_session):
    """An open BUY position + a new BUY signal must NOT be closed — we
    don't pyramid, but we also don't close a position that's still aligned
    with the current signal."""
    await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.1, risk_amount=50.0, risk_pct=0.5,
        entry_time=datetime.now(timezone.utc), broker_order_id="deal-abc-123",
    )
    await async_session.commit()

    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = [
        {
            "position": {"dealId": "deal-abc-123", "direction": "BUY", "size": 0.1, "level": 1.1050, "upl": 50.0},
            "market": {"epic": "EURUSD"},
        }
    ]

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "BUY")

    capital.close_position.assert_not_called()


@pytest.mark.asyncio
async def test_only_matching_epic_positions_considered(async_session):
    """A position open on a DIFFERENT pair must not be touched or
    considered when reconciling this instrument."""
    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = [
        {
            "position": {"dealId": "deal-gbp-1", "direction": "SELL", "size": 0.1, "level": 1.3000, "upl": 10.0},
            "market": {"epic": "GBPUSD"},
        }
    ]

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "BUY")

    capital.close_position.assert_not_called()


@pytest.mark.asyncio
async def test_close_position_failure_does_not_crash_and_leaves_db_trade_open(async_session):
    """If the broker's close call fails, we must not falsely mark the DB
    trade as closed — better to retry next cycle than to silently lose
    track of a still-open position."""
    trade_id = await TradeRepository.record_trade_open(
        async_session, instrument="EUR_USD", direction="BUY", entry_price=1.1000,
        stop_loss=1.0950, take_profit=1.1100, lot_size=0.1, risk_amount=50.0, risk_pct=0.5,
        entry_time=datetime.now(timezone.utc), broker_order_id="deal-abc-123",
    )
    await async_session.commit()

    capital = make_mock_capital_client()
    capital.get_open_positions.return_value = [
        {
            "position": {"dealId": "deal-abc-123", "direction": "BUY", "size": 0.1, "level": 1.1050, "upl": 50.0},
            "market": {"epic": "EURUSD"},
        }
    ]
    capital.close_position.side_effect = Exception("network error")

    await run_live_loop._reconcile_and_manage_position(async_session, capital, "EUR_USD", "SELL")

    trade = await TradeRepository.get_trade(async_session, trade_id)
    assert trade.outcome == "OPEN"  # left open since the close attempt failed
