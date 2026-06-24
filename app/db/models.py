"""
Database schema. Every table from the spec, as SQLAlchemy ORM models.

Design notes:
- All timestamps stored UTC, timezone-aware.
- Money/price fields use Numeric, not Float, to avoid binary floating point
  rounding errors compounding over thousands of trades.
- Nothing is ever hard-deleted; trades/signals are append-only history.
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, BigInteger, String, Float, Numeric, Boolean, DateTime,
    ForeignKey, Text, JSON, Index, UniqueConstraint
)
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.types import TypeDecorator

Base = declarative_base()


class PKBigInteger(TypeDecorator):
    """
    Dialect-aware primary key type. Postgres uses real BIGINT with a
    sequence and autoincrements correctly with plain BigInteger. SQLite,
    however, only auto-generates a rowid for a column declared exactly as
    `INTEGER PRIMARY KEY` — BigInteger gets BIGINT type affinity instead,
    which does NOT get SQLite's rowid-aliasing behavior, leaving `id` NULL
    on insert and violating the NOT NULL constraint.

    This matters beyond just "tests pass": without it, SQLite can never be
    used as a lightweight stand-in for local dev/testing, forcing every
    contributor to stand up real Postgres just to run the test suite — and
    a schema that silently behaves differently across dialects is exactly
    the kind of thing that should be made explicit, not discovered by
    accident months later.
    """
    impl = BigInteger
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "sqlite":
            return dialect.type_descriptor(Integer())
        return dialect.type_descriptor(BigInteger())


class Candle(Base):
    """Raw OHLCV data. The ground truth everything else derives from."""
    __tablename__ = "candles"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    instrument = Column(String(16), nullable=False, index=True)
    timeframe = Column(String(8), nullable=False, index=True)  # M15, M30, H1, H4, D1
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    open = Column(Numeric(12, 6), nullable=False)
    high = Column(Numeric(12, 6), nullable=False)
    low = Column(Numeric(12, 6), nullable=False)
    close = Column(Numeric(12, 6), nullable=False)
    volume = Column(BigInteger, nullable=False, default=0)
    complete = Column(Boolean, nullable=False, default=True)  # False = still-forming candle
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("instrument", "timeframe", "timestamp", name="uq_candle"),
        Index("ix_candle_lookup", "instrument", "timeframe", "timestamp"),
    )


class MarketRegime(Base):
    """Classified market state at a point in time, per instrument/timeframe."""
    __tablename__ = "market_regimes"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    instrument = Column(String(16), nullable=False, index=True)
    timeframe = Column(String(8), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    regime = Column(String(32), nullable=False)  # STRONG_UPTREND ... STRONG_DOWNTREND, RANGING
    adx = Column(Float)
    atr = Column(Float)
    bollinger_width = Column(Float)
    ema_bias = Column(Float)
    volatility_percentile = Column(Float)
    raw_features = Column(JSON)  # full feature snapshot for audit/debugging
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (Index("ix_regime_lookup", "instrument", "timeframe", "timestamp"),)


class Signal(Base):
    """Every generated signal, win or lose, taken or not. Append-only."""
    __tablename__ = "signals"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    instrument = Column(String(16), nullable=False, index=True)
    signal_type = Column(String(8), nullable=False)  # BUY, SELL, HOLD
    confidence_score = Column(Float, nullable=False)  # 0-100
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # explainability
    reasons = Column(JSON, nullable=False)  # list of {factor, contribution, detail}
    indicator_snapshot = Column(JSON, nullable=False)  # raw indicator values at signal time
    timeframes_used = Column(JSON, nullable=False)  # ["M15", "M30", "H1"]
    mtf_agreement = Column(Boolean, default=False)  # did all timeframes agree?

    regime_id = Column(BigInteger, ForeignKey("market_regimes.id"), nullable=True)
    news_sentiment_id = Column(BigInteger, ForeignKey("news_sentiment.id"), nullable=True)

    model_version_id = Column(BigInteger, ForeignKey("model_versions.id"), nullable=True)

    was_executed = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    trade = relationship("Trade", back_populates="signal", uselist=False)

    __table_args__ = (Index("ix_signal_lookup", "instrument", "timestamp"),)


class Trade(Base):
    """Every trade taken. The single most important table — used for all learning."""
    __tablename__ = "trades"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    signal_id = Column(BigInteger, ForeignKey("signals.id"), nullable=True)
    instrument = Column(String(16), nullable=False, index=True)
    direction = Column(String(8), nullable=False)  # BUY, SELL

    entry_price = Column(Numeric(12, 6), nullable=False)
    stop_loss = Column(Numeric(12, 6), nullable=False)
    take_profit = Column(Numeric(12, 6), nullable=True)
    exit_price = Column(Numeric(12, 6), nullable=True)

    lot_size = Column(Numeric(10, 4), nullable=False)
    risk_amount = Column(Numeric(12, 2), nullable=False)  # account currency
    risk_pct = Column(Float, nullable=False)

    entry_time = Column(DateTime(timezone=True), nullable=False)
    exit_time = Column(DateTime(timezone=True), nullable=True)

    profit_loss = Column(Numeric(12, 2), nullable=True)  # account currency
    profit_loss_pips = Column(Float, nullable=True)
    outcome = Column(String(8), nullable=True)  # WIN, LOSS, BREAKEVEN, OPEN

    confidence_score = Column(Float, nullable=True)
    market_regime = Column(String(32), nullable=True)
    session = Column(String(16), nullable=True)  # ASIAN, LONDON, NY, OVERLAP
    news_sentiment_score = Column(Float, nullable=True)

    broker = Column(String(32), default="CAPITAL_COM")
    broker_order_id = Column(String(64), nullable=True)
    is_paper = Column(Boolean, default=True)  # paper vs live — NEVER ambiguous

    screenshot_path = Column(String(256), nullable=True)
    notes = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at = Column(DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow)

    signal = relationship("Signal", back_populates="trade")
    analysis = relationship("PostTradeAnalysis", back_populates="trade", uselist=False)

    __table_args__ = (Index("ix_trade_lookup", "instrument", "entry_time"),)


class PostTradeAnalysis(Base):
    """AI-generated post-mortem for every closed trade."""
    __tablename__ = "post_trade_analysis"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    trade_id = Column(BigInteger, ForeignKey("trades.id"), nullable=False, unique=True)

    correct_factors = Column(JSON)  # indicators/reasons that were right
    incorrect_factors = Column(JSON)  # indicators/reasons that were wrong
    news_impact = Column(Text, nullable=True)
    summary = Column(Text, nullable=False)
    lessons = Column(JSON)  # structured: [{pattern, suggested_action}]

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    trade = relationship("Trade", back_populates="analysis")


class NewsEvent(Base):
    """Economic calendar events."""
    __tablename__ = "news_events"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    currency = Column(String(8), nullable=False, index=True)
    event_name = Column(String(128), nullable=False)
    impact = Column(String(8), nullable=False)  # LOW, MEDIUM, HIGH
    event_time = Column(DateTime(timezone=True), nullable=False, index=True)
    forecast = Column(String(32), nullable=True)
    previous = Column(String(32), nullable=True)
    actual = Column(String(32), nullable=True)
    source = Column(String(32), nullable=False, default="forexfactory")
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (Index("ix_news_event_lookup", "currency", "event_time"),)


class NewsSentiment(Base):
    """Aggregated sentiment scores per currency, over time."""
    __tablename__ = "news_sentiment"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    currency = Column(String(8), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    bullish_score = Column(Float, nullable=False)
    bearish_score = Column(Float, nullable=False)
    net_sentiment = Column(Float, nullable=False)  # bullish - bearish
    headline_count = Column(Integer, default=0)
    source_headlines = Column(JSON)  # list of headlines considered (titles only, not full text)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (Index("ix_sentiment_lookup", "currency", "timestamp"),)


class PerformanceMetric(Base):
    """Rolling performance snapshots, used to trigger retraining."""
    __tablename__ = "performance_metrics"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    window_trades = Column(Integer, nullable=False)  # e.g. last 50 trades
    win_rate = Column(Float, nullable=False)
    profit_factor = Column(Float, nullable=True)
    sharpe_ratio = Column(Float, nullable=True)
    max_drawdown_pct = Column(Float, nullable=True)
    expectancy = Column(Float, nullable=True)
    recovery_factor = Column(Float, nullable=True)
    avg_confidence_correct = Column(Float, nullable=True)
    avg_confidence_incorrect = Column(Float, nullable=True)
    model_version_id = Column(BigInteger, ForeignKey("model_versions.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)


class ModelVersion(Base):
    """Every trained model, with full lineage for audit and rollback."""
    __tablename__ = "model_versions"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    model_name = Column(String(64), nullable=False)  # "xgboost_signal_classifier"
    version = Column(String(32), nullable=False)  # semantic or timestamp-based
    file_path = Column(String(256), nullable=False)

    trained_at = Column(DateTime(timezone=True), nullable=False)
    train_window_start = Column(DateTime(timezone=True), nullable=False)
    train_window_end = Column(DateTime(timezone=True), nullable=False)
    validation_window_start = Column(DateTime(timezone=True), nullable=True)
    validation_window_end = Column(DateTime(timezone=True), nullable=True)

    hyperparameters = Column(JSON)
    feature_list = Column(JSON, nullable=False)
    training_metrics = Column(JSON)  # accuracy, precision, recall, etc. on val set
    walk_forward_results = Column(JSON)  # per-fold results

    status = Column(String(16), nullable=False, default="CANDIDATE")
    # CANDIDATE -> SHADOW -> ACTIVE -> RETIRED -> REJECTED

    shadow_test_results = Column(JSON, nullable=True)
    promoted_at = Column(DateTime(timezone=True), nullable=True)
    retired_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)

    __table_args__ = (UniqueConstraint("model_name", "version", name="uq_model_version"),)


class RewardLog(Base):
    """Reinforcement-learning-style reward signal per closed trade."""
    __tablename__ = "reward_log"

    id = Column(PKBigInteger, primary_key=True, autoincrement=True)
    trade_id = Column(BigInteger, ForeignKey("trades.id"), nullable=False)
    reward = Column(Float, nullable=False)  # signed, scaled
    state_features = Column(JSON, nullable=False)
    action_taken = Column(String(8), nullable=False)  # BUY, SELL, HOLD
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
