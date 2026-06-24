"""
Dashboard API. FastAPI backend serving the data the spec's dashboard
requirement asks for: live trades, signals, accuracy, regimes, news, model
status, performance. Read-only by design — this API does not expose any
trade-execution endpoints; placing/closing trades belongs in the
execution/risk layer, not the dashboard, to keep "viewing the system" and
"controlling the system" cleanly separated.
"""
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func, desc
import os

from app.db.session import AsyncSessionLocal, init_db_async
from app.db.models import Trade, Signal, MarketRegime, NewsEvent, ModelVersion, PerformanceMetric
from app.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db_async()
    yield


app = FastAPI(title="Forex AI Trading Dashboard API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend origin before deploying publicly
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    settings = get_settings()
    return {
        "status": "ok",
        "environment": settings.capital_environment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/trades/open")
async def get_open_trades(instrument: Optional[str] = None):
    async with AsyncSessionLocal() as session:
        query = select(Trade).where(Trade.outcome == "OPEN")
        if instrument:
            query = query.where(Trade.instrument == instrument)
        query = query.order_by(desc(Trade.entry_time))
        result = await session.execute(query)
        trades = result.scalars().all()
        return [_trade_to_dict(t) for t in trades]


@app.get("/api/trades/recent")
async def get_recent_trades(limit: int = Query(50, le=500), instrument: Optional[str] = None):
    async with AsyncSessionLocal() as session:
        query = select(Trade).where(Trade.outcome.in_(["WIN", "LOSS", "BREAKEVEN"]))
        if instrument:
            query = query.where(Trade.instrument == instrument)
        query = query.order_by(desc(Trade.exit_time)).limit(limit)
        result = await session.execute(query)
        trades = result.scalars().all()
        return [_trade_to_dict(t) for t in trades]


@app.get("/api/signals/recent")
async def get_recent_signals(limit: int = Query(50, le=500), instrument: Optional[str] = None):
    async with AsyncSessionLocal() as session:
        query = select(Signal)
        if instrument:
            query = query.where(Signal.instrument == instrument)
        query = query.order_by(desc(Signal.timestamp)).limit(limit)
        result = await session.execute(query)
        signals = result.scalars().all()
        return [_signal_to_dict(s) for s in signals]


@app.get("/api/performance/summary")
async def get_performance_summary(window_days: int = 30):
    """
    Computes win rate, profit factor, total P&L directly from closed trades
    in the window — NOT from the cached performance_metrics table, so the
    dashboard never shows stale numbers if the background job that
    populates that table hasn't run recently. (performance_metrics is still
    useful for historical trend charts — see /api/performance/history.)
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
    async with AsyncSessionLocal() as session:
        query = select(Trade).where(
            Trade.outcome.in_(["WIN", "LOSS", "BREAKEVEN"]),
            Trade.exit_time >= cutoff,
        )
        result = await session.execute(query)
        trades = result.scalars().all()

        if not trades:
            return {
                "window_days": window_days, "total_trades": 0, "win_rate": 0.0,
                "profit_factor": 0.0, "total_pnl": 0.0, "wins": 0, "losses": 0,
            }

        wins = [t for t in trades if t.outcome == "WIN"]
        losses = [t for t in trades if t.outcome == "LOSS"]
        gross_profit = sum(float(t.profit_loss) for t in wins if t.profit_loss)
        gross_loss = abs(sum(float(t.profit_loss) for t in losses if t.profit_loss))
        total_pnl = sum(float(t.profit_loss) for t in trades if t.profit_loss)

        return {
            "window_days": window_days,
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(trades) * 100, 2),
            "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else None,
            "total_pnl": round(total_pnl, 2),
        }


@app.get("/api/performance/history")
async def get_performance_history(limit: int = Query(100, le=1000)):
    async with AsyncSessionLocal() as session:
        query = select(PerformanceMetric).order_by(desc(PerformanceMetric.timestamp)).limit(limit)
        result = await session.execute(query)
        metrics = result.scalars().all()
        return [
            {
                "timestamp": m.timestamp.isoformat(),
                "win_rate": m.win_rate,
                "profit_factor": m.profit_factor,
                "sharpe_ratio": m.sharpe_ratio,
                "max_drawdown_pct": m.max_drawdown_pct,
                "expectancy": m.expectancy,
            }
            for m in reversed(metrics)  # chronological order for charting
        ]


@app.get("/api/regimes/current")
async def get_current_regimes(instruments: Optional[str] = None):
    """instruments: comma-separated list, e.g. 'EUR_USD,GBP_USD'. If omitted,
    returns the most recent regime classification per instrument across all
    tracked instruments."""
    settings = get_settings()
    instrument_list = instruments.split(",") if instruments else settings.instruments

    async with AsyncSessionLocal() as session:
        results = {}
        for instrument in instrument_list:
            query = (
                select(MarketRegime)
                .where(MarketRegime.instrument == instrument)
                .order_by(desc(MarketRegime.timestamp))
                .limit(1)
            )
            result = await session.execute(query)
            regime = result.scalar_one_or_none()
            if regime:
                results[instrument] = {
                    "regime": regime.regime,
                    "timestamp": regime.timestamp.isoformat(),
                    "adx": regime.adx,
                    "atr": regime.atr,
                    "volatility_percentile": regime.volatility_percentile,
                }
        return results


@app.get("/api/news/upcoming")
async def get_upcoming_news(within_hours: int = 24):
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=within_hours)
    async with AsyncSessionLocal() as session:
        query = (
            select(NewsEvent)
            .where(NewsEvent.event_time >= now, NewsEvent.event_time <= cutoff)
            .order_by(NewsEvent.event_time)
        )
        result = await session.execute(query)
        events = result.scalars().all()
        return [
            {
                "currency": e.currency, "event_name": e.event_name, "impact": e.impact,
                "event_time": e.event_time.isoformat(), "forecast": e.forecast, "previous": e.previous,
            }
            for e in events
        ]


@app.get("/api/models/status")
async def get_model_status():
    async with AsyncSessionLocal() as session:
        query = select(ModelVersion).order_by(desc(ModelVersion.created_at)).limit(20)
        result = await session.execute(query)
        models = result.scalars().all()
        return [
            {
                "model_name": m.model_name, "version": m.version, "status": m.status,
                "trained_at": m.trained_at.isoformat() if m.trained_at else None,
                "training_metrics": m.training_metrics,
                "promoted_at": m.promoted_at.isoformat() if m.promoted_at else None,
            }
            for m in models
        ]


def _trade_to_dict(t: Trade) -> dict:
    return {
        "id": t.id,
        "instrument": t.instrument,
        "direction": t.direction,
        "entry_price": float(t.entry_price) if t.entry_price else None,
        "stop_loss": float(t.stop_loss) if t.stop_loss else None,
        "take_profit": float(t.take_profit) if t.take_profit else None,
        "exit_price": float(t.exit_price) if t.exit_price else None,
        "lot_size": float(t.lot_size) if t.lot_size else None,
        "entry_time": t.entry_time.isoformat() if t.entry_time else None,
        "exit_time": t.exit_time.isoformat() if t.exit_time else None,
        "profit_loss": float(t.profit_loss) if t.profit_loss is not None else None,
        "outcome": t.outcome,
        "confidence_score": t.confidence_score,
        "market_regime": t.market_regime,
        "is_paper": t.is_paper,
    }


def _signal_to_dict(s: Signal) -> dict:
    return {
        "id": s.id,
        "instrument": s.instrument,
        "signal_type": s.signal_type,
        "confidence_score": s.confidence_score,
        "timestamp": s.timestamp.isoformat() if s.timestamp else None,
        "reasons": s.reasons,
        "mtf_agreement": s.mtf_agreement,
        "was_executed": s.was_executed,
    }


# Static dashboard frontend. Mounted LAST and at the root path so it acts as
# a catch-all for anything not matched by the /api/* routes above — mounting
# it earlier or before route registration would shadow the API routes.
_static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(_static_dir):
    app.mount("/", StaticFiles(directory=_static_dir, html=True), name="dashboard")
