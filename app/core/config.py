"""
Central configuration. Loads from environment variables / .env file.
NEVER hardcode secrets here. NEVER log secret values.
"""
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Capital.com
    capital_api_key: str = ""        # X-CAP-API-KEY, from Settings > API integrations
    capital_identifier: str = ""     # your Capital.com login email
    capital_password: str = ""       # the CUSTOM password you set when generating the API key
    capital_environment: str = "demo"  # "demo" | "live"

    # Database
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "forex_ai"
    postgres_user: str = "forex_ai"
    postgres_password: str = "changeme"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379

    # News
    newsapi_key: str = ""
    forexfactory_calendar_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    # App
    app_env: str = "development"
    log_level: str = "INFO"

    # Risk hard limits
    max_risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_drawdown_pct: float = 10.0
    kill_switch_enabled: bool = True

    # Execution gate. Defaults to False: the live loop computes and logs
    # every decision but does NOT call the broker's order-placement endpoint
    # until this is explicitly set to True. This exists so a fresh checkout
    # of this project never places an order — paper or live — without a
    # deliberate, explicit choice. Setting this True on a "demo" environment
    # places real demo-account orders (fake money); setting it True on
    # "live" places real orders with real money.
    auto_execute_trades: bool = False

    # Instruments (Capital.com "epic" naming convention for forex pairs)
    instruments: List[str] = [
        "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD",
    ]

    timeframes: List[str] = ["M15", "M30", "H1"]

    @property
    def capital_base_url(self) -> str:
        if self.capital_environment == "live":
            return "https://api-capital.backend-capital.com"
        return "https://demo-api-capital.backend-capital.com"

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sync_database_url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    def validate_for_live_trading(self) -> None:
        """Hard safety check. Call this before allowing ANY live order placement."""
        if self.capital_environment == "live":
            if not self.kill_switch_enabled:
                raise RuntimeError("Refusing to trade live with kill switch disabled.")
            if not self.capital_api_key or not self.capital_identifier or not self.capital_password:
                raise RuntimeError("Live trading requires Capital.com credentials.")
            if self.auto_execute_trades:
                # Not blocking — this is intentionally allowed once the two
                # checks above pass — but logged loudly so it is never
                # ambiguous in a transcript/log file that real money is
                # actually on the line for this run.
                import logging
                logging.getLogger(__name__).warning(
                    "LIVE TRADING WITH AUTO-EXECUTION ENABLED. Real orders with real money "
                    "will be placed automatically. Confirm this is intentional."
                )


@lru_cache
def get_settings() -> Settings:
    return Settings()
