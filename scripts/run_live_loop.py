"""
Live trading loop. The orchestration script that ties every tested module
together into a running (paper or live, gated by CAPITAL_ENVIRONMENT) system.

This script is intentionally straightforward to read top-to-bottom: fetch
data -> compute indicators -> classify regime -> generate signal -> check
news -> check risk -> (paper) record trade. Each step delegates to an
already-tested module; this file's only job is sequencing and persistence,
not reimplementing logic that's already covered by the test suite.

Run with: python -m scripts.run_live_loop
"""
import asyncio
import logging
import time
from datetime import datetime, timezone

from app.core.config import get_settings
from app.data_engine.capital_client import CapitalComClient, CapitalComAPIError, to_epic
from app.indicators.aggregator import compute_all_indicators
from app.agents.news_agent import NewsAgent
from app.agents.risk_agent import RiskManagerAgent
from app.agents.market_analyst_agent import MarketAnalystAgent
from app.risk.manager import AccountState, RiskManager, RiskLimits
from app.db.session import AsyncSessionLocal, init_db_async
from app.db.trade_repository import TradeRepository
from app.db.models import Signal as SignalModel, MarketRegime as MarketRegimeModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("live_loop")

POLL_INTERVAL_SECONDS = 60  # check for new completed candles once per minute
CANDLES_PER_FETCH = 250  # enough for EMA200 warmup with margin

# Capital.com epics for forex majors are plain concatenated currency codes
# (EURUSD), with no separator — unlike OANDA's EUR_USD. This map lets the
# live loop figure out which two currencies a pair touches (for the News
# Agent) without guessing at a separator that no longer exists.
_PAIR_CURRENCIES = {
    "EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "USDJPY": ("USD", "JPY"),
    "USDCHF": ("USD", "CHF"), "AUDUSD": ("AUD", "USD"), "USDCAD": ("USD", "CAD"),
    "NZDUSD": ("NZD", "USD"),
}


def _currencies_for_pair(instrument: str) -> set:
    if instrument in _PAIR_CURRENCIES:
        return set(_PAIR_CURRENCIES[instrument])
    if "_" in instrument:  # tolerate old OANDA-style names if a user kept them in config
        return set(instrument.split("_"))
    # last-resort fallback: assume a standard 6-letter pair code (e.g. EURUSD)
    if len(instrument) == 6:
        return {instrument[:3], instrument[3:]}
    return set()


async def _reconcile_and_manage_position(
    session, capital: CapitalComClient, instrument: str, new_signal_direction: str,
) -> None:
    """
    Checks the BROKER's real open positions for this instrument (ground
    truth, not our DB) and:
      - If the broker shows no open position but our DB thinks one is
        open, mark it closed in the DB using the broker's own exit data —
        this handles the stop-loss/take-profit being hit since our last cycle.
      - If a position is open in the OPPOSITE direction to the new signal,
        close it before any new entry logic runs (matches the documented
        behavior of Capital.com's own reference trading bot: this API does
        not support hedged opposing positions in the same pair here).
      - If a position is open in the SAME direction as the new signal, leave
        it alone — we don't pyramid into existing positions.
    """
    epic = to_epic(instrument)
    broker_positions = capital.get_open_positions()
    matching = [p for p in broker_positions if p.get("market", {}).get("epic") == epic]

    db_open_trades = await TradeRepository.get_open_trades(session, instrument=instrument)

    if not matching:
        # Broker shows nothing open for this pair. If our DB disagrees,
        # the position closed (SL/TP hit) since our last cycle without us
        # processing it — reconcile using whatever we can infer; we don't
        # have the exact fill price, so we mark it closed at zero P&L
        # delta rather than guess, and flag it clearly in notes for the
        # Learning Agent / a human to reconcile precisely from the broker's
        # GET /history/transactions if exact P&L matters.
        for trade in db_open_trades:
            logger.warning(
                f"{instrument}: DB shows trade {trade.id} open but broker shows no matching "
                f"position — marking closed in DB as reconciliation (P&L unknown, check broker history)"
            )
            await TradeRepository.record_trade_close(
                session, trade.id, exit_price=float(trade.entry_price),
                exit_time=datetime.now(timezone.utc), profit_loss=0.0, profit_loss_pips=0.0,
            )
        await session.commit()
        return

    for position in matching:
        pos_direction = position.get("position", {}).get("direction")
        deal_id = position.get("position", {}).get("dealId")

        if pos_direction and pos_direction != new_signal_direction:
            logger.info(
                f"{instrument}: closing existing {pos_direction} position (dealId={deal_id}) "
                f"— new signal is {new_signal_direction}"
            )
            try:
                capital.close_position(deal_id)
            except Exception as e:
                logger.error(f"{instrument}: failed to close position {deal_id}: {e}")
                continue

            matching_db_trade = next(
                (t for t in db_open_trades if t.broker_order_id == deal_id), None
            )
            if matching_db_trade:
                exit_price = float(position.get("position", {}).get("level", matching_db_trade.entry_price))
                pnl = float(position.get("position", {}).get("upl", 0.0))  # unrealized P&L at close time
                await TradeRepository.record_trade_close(
                    session, matching_db_trade.id, exit_price=exit_price,
                    exit_time=datetime.now(timezone.utc), profit_loss=pnl,
                    profit_loss_pips=0.0,  # pip distance not reliably derivable from this payload; left for post-hoc reconciliation
                )
                await session.commit()


async def run_one_cycle(
    capital: CapitalComClient,
    news_agent: NewsAgent,
    risk_agent: RiskManagerAgent,
    market_analyst: MarketAnalystAgent,
    settings,
) -> None:
    for instrument in settings.instruments:
        try:
            await _process_instrument(instrument, capital, news_agent, risk_agent, market_analyst, settings)
        except CapitalComAPIError as e:
            logger.error(f"Capital.com API error processing {instrument}: {e}")
        except Exception as e:
            logger.exception(f"Unexpected error processing {instrument}: {e}")


async def _process_instrument(
    instrument: str, capital: CapitalComClient, news_agent: NewsAgent,
    risk_agent: RiskManagerAgent, market_analyst: MarketAnalystAgent, settings,
) -> None:
    # 1. Fetch + indicator-enrich every configured timeframe
    timeframe_dfs = {}
    for tf in settings.timeframes:
        raw_df = capital.get_candles(instrument, tf, count=CANDLES_PER_FETCH)
        raw_df = raw_df[raw_df["complete"]]  # never act on a still-forming candle
        if raw_df.empty:
            logger.warning(f"{instrument} {tf}: no complete candles returned, skipping")
            return
        indexed = raw_df.set_index("timestamp")
        timeframe_dfs[tf] = compute_all_indicators(indexed)

    # 2. Full market analysis (regime + adaptive params + MTF signal + Fib + S/R)
    analysis = market_analyst.analyze(instrument, timeframe_dfs, require_mtf_agreement=True)
    logger.info(analysis.summary)

    async with AsyncSessionLocal() as session:
        # persist the regime snapshot and signal regardless of whether we trade —
        # per spec, "no trade should ever be discarded" extends in spirit to
        # signals and regimes too: this is the system's observability trail.
        session.add(MarketRegimeModel(
            instrument=instrument, timeframe=market_analyst.primary_timeframe,
            timestamp=analysis.timestamp, regime=analysis.regime.regime,
            adx=analysis.regime.adx, atr=analysis.regime.atr,
            bollinger_width=analysis.regime.bollinger_width, ema_bias=analysis.regime.ema_bias,
            volatility_percentile=analysis.regime.volatility_percentile,
            raw_features=analysis.regime.raw_features,
        ))

        signal_row = SignalModel(
            instrument=instrument, signal_type=analysis.signal.signal_type,
            confidence_score=analysis.signal.confidence_score, timestamp=analysis.signal.timestamp,
            reasons=[{"factor": r.factor, "contribution": r.contribution, "detail": r.detail}
                     for r in analysis.signal.reasons],
            indicator_snapshot=analysis.signal.indicator_snapshot,
            timeframes_used=analysis.signal.timeframes_used, mtf_agreement=analysis.signal.mtf_agreement,
        )
        session.add(signal_row)
        await session.flush()
        await session.commit()

        if analysis.signal.signal_type == "HOLD":
            return

        # 2.5. Manage any EXISTING open position for this instrument before
        # considering a new entry. The spec note in the Java reference bot
        # (capital-com-sv/api-java-samples) is the right behavior here too:
        # "multiple entries in different directions are not supported... if
        # it receives a signal in the opposite direction, the existing
        # position is closed." We do the same, and we sync against the
        # BROKER's actual open positions (not just our DB), since a crash or
        # restart could otherwise leave the DB believing a position is open
        # that the broker already closed (stop/target hit) or vice versa.
        if settings.auto_execute_trades:
            await _reconcile_and_manage_position(
                session, capital, instrument, analysis.signal.signal_type,
            )

        # 3. News check — currencies relevant to this pair
        relevant_currencies = _currencies_for_pair(instrument)
        news_agent.refresh_calendar()
        advisory = news_agent.get_advisory(relevant_currencies=relevant_currencies)
        if advisory.block_new_trades:
            logger.info(f"{instrument}: trade blocked by news agent — {advisory.reasons}")
            return

        # 4. Risk check — pull REAL account state from the broker, not a cache
        account_summary = capital.get_account_summary()
        open_count = await TradeRepository.count_open_positions(session)
        exposure = await TradeRepository.get_exposure_pct_by_instrument(session)

        account = AccountState(
            balance=float(account_summary.get("balance", 0)),
            equity=float(account_summary.get("NAV", account_summary.get("balance", 0))),
            open_positions_count=open_count,
        )

        primary_df = timeframe_dfs[market_analyst.primary_timeframe]
        atr = float(primary_df["atr_14"].iloc[-1])
        entry_price = float(primary_df["close"].iloc[-1])

        decision = risk_agent.decide(
            account, instrument, entry_price, atr, analysis.signal.signal_type,
            analysis.strategy_adjustment, news_advisory=advisory,
            existing_exposure_pct_by_instrument=exposure,
        )

        if not decision.approval.approved:
            logger.info(f"{instrument}: trade rejected — {decision.approval.rejection_reasons}")
            return

        # 5. Execute (or simulate, depending on auto_execute_trades) and
        # record the trade. is_paper is driven by settings, never assumed —
        # this is the one flag standing between "paper" and "real money".
        is_paper = settings.capital_environment != "live"
        stop_loss_price = decision.stop_loss_price
        take_profit_price = decision.take_profit_price

        logger.info(
            f"{instrument}: {analysis.signal.signal_type} approved, lot_size={decision.approval.lot_size}, "
            f"sl={stop_loss_price}, tp={take_profit_price}, paper={is_paper}, "
            f"auto_execute={settings.auto_execute_trades}"
        )

        broker_order_id = None
        actual_entry_price = entry_price  # may be replaced below with the real fill price

        if settings.auto_execute_trades:
            try:
                confirmed_deal = capital.place_market_order(
                    instrument, analysis.signal.signal_type, size=decision.approval.lot_size,
                    stop_loss_price=stop_loss_price, take_profit_price=take_profit_price,
                )
                broker_order_id = confirmed_deal.get("dealId")
                # Use the REAL fill price the broker confirmed, not the price
                # we observed a moment earlier when generating the signal —
                # markets move between decision and execution, and the
                # trade record should reflect what actually happened.
                actual_entry_price = float(confirmed_deal.get("level", entry_price))
                logger.info(f"{instrument}: order EXECUTED, dealId={broker_order_id}, fill={actual_entry_price}")
            except Exception as e:
                # A rejected/failed order must NEVER be recorded as an open
                # trade. Log it and stop — do not fall through to
                # record_trade_open below.
                logger.error(f"{instrument}: order execution FAILED, not recording a trade: {e}")
                return
        else:
            logger.info(f"{instrument}: auto_execute_trades is False — decision logged only, no order placed")

        await TradeRepository.record_trade_open(
            session, instrument=instrument, direction=analysis.signal.signal_type,
            entry_price=actual_entry_price, stop_loss=stop_loss_price or 0.0,
            take_profit=take_profit_price or 0.0,
            lot_size=decision.approval.lot_size, risk_amount=decision.approval.risk_amount,
            risk_pct=decision.approval.risk_pct, entry_time=datetime.now(timezone.utc),
            signal_id=signal_row.id, confidence_score=analysis.signal.confidence_score,
            market_regime=analysis.regime.regime, broker_order_id=broker_order_id, is_paper=is_paper,
        )
        await session.commit()


async def main():
    settings = get_settings()
    settings.validate_for_live_trading()

    logger.info(f"Starting live loop. Environment: {settings.capital_environment}")
    await init_db_async()

    capital = CapitalComClient()
    news_agent = NewsAgent()
    risk_manager = RiskManager(RiskLimits(
        max_risk_per_trade_pct=settings.max_risk_per_trade_pct,
        max_daily_loss_pct=settings.max_daily_loss_pct,
        max_weekly_loss_pct=settings.max_weekly_loss_pct,
        max_drawdown_pct=settings.max_drawdown_pct,
        kill_switch_enabled=settings.kill_switch_enabled,
    ))
    risk_agent = RiskManagerAgent(risk_manager)
    market_analyst = MarketAnalystAgent(primary_timeframe="H1")

    try:
        while True:
            await run_one_cycle(capital, news_agent, risk_agent, market_analyst, settings)
            time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Shutting down live loop.")
    finally:
        capital.close()


if __name__ == "__main__":
    asyncio.run(main())
