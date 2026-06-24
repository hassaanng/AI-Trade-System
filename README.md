# Forex AI Trading Ecosystem

A modular, self-learning forex trading system: multi-timeframe signal generation,
adaptive regime-based strategy switching, ML-driven signal scoring, institutional-grade
risk management, and a live dashboard - built incrementally with real tests at every layer.

**Status:** Fully wired for live (paper or real) automated trading, gated behind one explicit
safety flag. By default (`AUTO_EXECUTE_TRADES=false`) the system computes and logs every
trade decision but places no orders — a safe way to watch it run. Set `AUTO_EXECUTE_TRADES=true`
in `.env` to have it actually place orders through Capital.com (fake money on a `demo`
account, real money on a `live` account).

---

## Architecture

```
app/
  core/            config (.env-driven settings)
  data_engine/     Capital.com REST client - historical + live candles (session-based auth)
  indicators/      RSI, MACD, EMA/SMA, ADX, Bollinger, ATR, swings, structure, S/R, volume
  fibonacci/       retracement/extension levels from confirmed swings
  signals/         multi-timeframe weighted scoring engine, explainable BUY/SELL/HOLD
  regime/          6-state market regime classifier + adaptive strategy parameters
  risk/            position sizing, ATR stops, kill switch, trade approval gate
  backtest/        realistic execution simulation + walk-forward validation
  ml/              feature engineering, RF/XGBoost/LightGBM training, leakage-safe pipeline
  news/            economic calendar client + lexicon-based sentiment scoring
  agents/          News Agent, Market Analyst Agent, Risk Manager Agent, Learning Agent,
                   post-trade analyzer
  db/              SQLAlchemy schema (10 tables) + trade repository (append-only)
  dashboard/       FastAPI backend + static dashboard frontend

scripts/
  test_capital_connection.py run this first to verify your Capital.com setup
  run_live_loop.py           the orchestration loop tying everything together

tests/             186 tests covering every module above
docker/            Dockerfile + docker-compose.yml
```

## Order execution

`app/data_engine/capital_client.py` includes real order placement
(`place_market_order`, `confirm_order`, `get_open_positions`, `close_position`).
`confirm_order` specifically guards against Capital.com's own documented gotcha:
a successful `POST /positions` response does NOT guarantee the trade opened — the
client always checks `/confirms/{dealReference}` and raises if the deal was rejected,
so a rejected order can never be silently recorded as a successful trade.

`scripts/run_live_loop.py` closes an opposing position automatically when a new
signal appears in the other direction (e.g. an open BUY gets closed if a SELL signal
fires), and reconciles the database against the broker's real open positions every
cycle — so a stop-loss or take-profit hit between cycles never leaves a phantom
"open" trade in the database.

## Broker: Capital.com (switched from OANDA)

This project originally used OANDA, but OANDA is not available in some countries
(including Pakistan), so the data/broker layer was switched to Capital.com. The swap
only touched `app/data_engine/`, `app/core/config.py`, and a few default values
(broker name, instrument naming) — every other module (indicators, signals, risk,
backtest, ML, agents) was untouched, because the new `CapitalComClient` exposes the
exact same method names and return shapes as the old `OandaClient`. The old OANDA
client and its test/connection-script are kept in the repo (with a `.reference`
suffix on the retired files) in case you ever need to switch back or compare.

Capital.com's session model is different from OANDA's: instead of one long-lived
token, you log in once to get two short-lived tokens that expire after 10 minutes
of inactivity. The client handles re-login automatically and transparently — this
is the one piece of genuinely new logic, and it has its own dedicated tests in
`tests/test_capital_client.py`.

## Why this design

Every module above was built, then actually executed against real or realistic synthetic
data, then tested - not just written. Along the way this caught and fixed 10 real bugs,
including:

- An RSI implementation that diverged from the industry-standard Wilder method
- A floating-point precision bug that silently undersized positions by ~5% on round-number stops
- A critical infinite loop in the backtester that made it hang forever after the first trade
- A sentiment-analysis false positive where "Non-Farm Payrolls" was misread as a negated
  (bearish) term because "non-farm" contains the substring "no"
- A SQLite/Postgres schema portability issue with BigInteger primary keys
- An import-time database connection that broke testability

See the test suite (`tests/`) for the full record - every fix has a regression test.

## Setup

1. **Get Capital.com credentials** (free): create an account at https://capital.com,
   turn on Two-Factor Authentication, then generate an API key under
   Settings > API integrations.
2. **Configure**:
   ```bash
   cp .env.example .env
   # edit .env: fill in CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD,
   # set a real POSTGRES_PASSWORD
   ```
3. **Verify your Capital.com connection** (no Docker needed for this step):
   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   python scripts/test_capital_connection.py
   ```
4. **Run the full stack with Docker**:
   ```bash
   cd docker
   docker compose up --build
   ```
   This starts Postgres, Redis, the FastAPI dashboard (port 8000), and the
   background live-loop worker.
5. **Open the dashboard**: http://localhost:8000

## Running tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

All 186 tests should pass. If you change any module, re-run the full suite -
several tests specifically guard against lookahead bias and ML data leakage,
which are easy to reintroduce accidentally.

## Safety notes - read before going live

- `AUTO_EXECUTE_TRADES` in `.env` defaults to `false`. While false, the system computes
  and logs every decision but places NO orders at all - this is the safe way to first
  watch the system run. Setting it to `true` makes it actually place orders.
- `CAPITAL_ENVIRONMENT` in `.env` defaults to `demo`. Changing it to `live` is the
  ONLY thing that exposes real money - every script checks this value explicitly.
- Both flags are independent: `demo` + `true` = real orders with fake money (the
  recommended way to test execution end-to-end). `live` + `true` = real orders with
  real money - only do this after extensive testing on demo.
- The kill switch (`app/risk/manager.py`) halts ALL trading on daily loss, weekly loss,
  or max drawdown breach, and **stays halted until a human explicitly resets it**.
- `scripts/run_live_loop.py` stops short of placing real broker orders by design.
  Review `app/risk/manager.py` and `app/agents/risk_agent.py` thoroughly, paper-trade
  for a meaningful stretch, and only then wire up real order placement deliberately.
- This is not financial advice and carries real risk of loss. Test thoroughly on a
  practice account before considering live capital.
