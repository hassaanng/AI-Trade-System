"""
Tests for the dashboard API. Uses FastAPI's TestClient with the app's real
routes, but patches the DB session factory to point at an in-memory SQLite
DB seeded with known data — so we verify the actual HTTP responses, not just
the underlying repository functions (already tested in test_trade_memory.py).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone, timedelta
from decimal import Decimal
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from httpx import ASGITransport, AsyncClient

from app.db.models import Base, Trade, Signal, MarketRegime, NewsEvent


@pytest_asyncio.fixture
async def seeded_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    Session = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(timezone.utc)

    async with Session() as session:
        # one open trade
        session.add(Trade(
            instrument="EUR_USD", direction="BUY", entry_price=Decimal("1.1000"),
            stop_loss=Decimal("1.0950"), take_profit=Decimal("1.1100"), lot_size=Decimal("0.2"),
            risk_amount=Decimal("100"), risk_pct=1.0, entry_time=now, outcome="OPEN",
        ))
        # two closed trades, one win one loss
        session.add(Trade(
            instrument="EUR_USD", direction="BUY", entry_price=Decimal("1.0900"),
            stop_loss=Decimal("1.0850"), take_profit=Decimal("1.1000"), exit_price=Decimal("1.1000"),
            lot_size=Decimal("0.2"), risk_amount=Decimal("100"), risk_pct=1.0,
            entry_time=now - timedelta(hours=5), exit_time=now - timedelta(hours=4),
            profit_loss=Decimal("200"), outcome="WIN",
        ))
        session.add(Trade(
            instrument="GBP_USD", direction="SELL", entry_price=Decimal("1.3000"),
            stop_loss=Decimal("1.3050"), take_profit=Decimal("1.2900"), exit_price=Decimal("1.3050"),
            lot_size=Decimal("0.2"), risk_amount=Decimal("100"), risk_pct=1.0,
            entry_time=now - timedelta(hours=3), exit_time=now - timedelta(hours=2),
            profit_loss=Decimal("-100"), outcome="LOSS",
        ))
        # a signal
        session.add(Signal(
            instrument="EUR_USD", signal_type="BUY", confidence_score=82.5, timestamp=now,
            reasons=[{"factor": "RSI Oversold", "contribution": 15.0, "detail": "RSI 28"}],
            indicator_snapshot={"rsi_14": 28.0}, timeframes_used=["M15", "M30", "H1"],
            mtf_agreement=True,
        ))
        # a regime snapshot
        session.add(MarketRegime(
            instrument="EUR_USD", timeframe="H1", timestamp=now, regime="UPTREND",
            adx=28.5, atr=0.0021, bollinger_width=0.015, ema_bias=0.4, volatility_percentile=60.0,
        ))
        # an upcoming news event
        session.add(NewsEvent(
            currency="USD", event_name="Non-Farm Payrolls", impact="HIGH",
            event_time=now + timedelta(hours=2), forecast="180K", previous="175K",
        ))
        await session.commit()

    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def client(seeded_engine, monkeypatch):
    """Patches app.dashboard.api.main's session factory to use our seeded
    in-memory engine instead of the real Postgres connection."""
    import app.dashboard.api.main as api_module
    TestSessionLocal = async_sessionmaker(seeded_engine, expire_on_commit=False)
    monkeypatch.setattr(api_module, "AsyncSessionLocal", TestSessionLocal)

    transport = ASGITransport(app=api_module.app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health_endpoint(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_open_trades_endpoint_returns_only_open(client):
    resp = await client.get("/api/trades/open")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["outcome"] == "OPEN"
    assert data[0]["instrument"] == "EUR_USD"


@pytest.mark.asyncio
async def test_open_trades_filters_by_instrument(client):
    resp = await client.get("/api/trades/open?instrument=GBP_USD")
    assert resp.status_code == 200
    assert resp.json() == []  # no open GBP_USD trades in fixture


@pytest.mark.asyncio
async def test_recent_trades_endpoint_returns_closed_trades(client):
    resp = await client.get("/api/trades/recent")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    outcomes = {t["outcome"] for t in data}
    assert outcomes == {"WIN", "LOSS"}


@pytest.mark.asyncio
async def test_recent_trades_limit_param(client):
    resp = await client.get("/api/trades/recent?limit=1")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


@pytest.mark.asyncio
async def test_recent_signals_endpoint(client):
    resp = await client.get("/api/signals/recent")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["signal_type"] == "BUY"
    assert data[0]["confidence_score"] == 82.5
    assert data[0]["mtf_agreement"] is True


@pytest.mark.asyncio
async def test_performance_summary_computes_correctly(client):
    resp = await client.get("/api/performance/summary?window_days=30")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_trades"] == 2
    assert data["wins"] == 1
    assert data["losses"] == 1
    assert data["win_rate"] == 50.0
    assert data["total_pnl"] == pytest.approx(100.0)  # +200 - 100
    assert data["profit_factor"] == pytest.approx(2.0)  # 200 gross profit / 100 gross loss


@pytest.mark.asyncio
async def test_performance_summary_empty_window_no_crash(client):
    resp = await client.get("/api/performance/summary?window_days=0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_trades"] == 0
    assert data["win_rate"] == 0.0


@pytest.mark.asyncio
async def test_regimes_current_endpoint(client):
    resp = await client.get("/api/regimes/current?instruments=EUR_USD")
    assert resp.status_code == 200
    data = resp.json()
    assert "EUR_USD" in data
    assert data["EUR_USD"]["regime"] == "UPTREND"
    assert data["EUR_USD"]["adx"] == 28.5


@pytest.mark.asyncio
async def test_regimes_current_missing_instrument_omitted(client):
    resp = await client.get("/api/regimes/current?instruments=USD_CHF")
    assert resp.status_code == 200
    assert resp.json() == {}  # no regime data seeded for USD_CHF, shouldn't crash or fabricate


@pytest.mark.asyncio
async def test_upcoming_news_endpoint(client):
    resp = await client.get("/api/news/upcoming?within_hours=24")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["event_name"] == "Non-Farm Payrolls"
    assert data[0]["impact"] == "HIGH"


@pytest.mark.asyncio
async def test_upcoming_news_excludes_events_outside_window(client):
    resp = await client.get("/api/news/upcoming?within_hours=1")
    assert resp.status_code == 200
    assert resp.json() == []  # NFP is 2 hours away, outside a 1-hour window


@pytest.mark.asyncio
async def test_model_status_endpoint_empty_no_crash(client):
    resp = await client.get("/api/models/status")
    assert resp.status_code == 200
    assert resp.json() == []  # no models seeded, must not crash
