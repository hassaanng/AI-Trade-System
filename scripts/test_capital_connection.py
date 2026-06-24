"""
Run this FIRST, on your own machine, after filling in your .env file.
It verifies your Capital.com credentials work and pulls a small sample of
real candles, without placing any orders or risking any money.

Usage:
    cp .env.example .env
    # edit .env, fill in CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD
    pip install -r requirements.txt
    python scripts/test_capital_connection.py

Before this will work you need, on the Capital.com platform:
    1. A demo (or live) trading account
    2. Two-Factor Authentication (2FA) turned ON (required before key generation)
    3. An API key generated under Settings > API integrations, with a
       CUSTOM PASSWORD you set during generation — that custom password is
       what goes in CAPITAL_PASSWORD, not your account login password.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.data_engine.capital_client import CapitalComClient, CapitalComAPIError
from app.core.config import get_settings


def main():
    settings = get_settings()

    print(f"Environment: {settings.capital_environment}")
    print(f"Base URL:    {settings.capital_base_url}")

    if settings.capital_environment == "live":
        print("\n⚠️  WARNING: CAPITAL_ENVIRONMENT is set to 'live'.")
        print("   This script only reads data and won't place trades, but")
        print("   double check this is intentional before going further.\n")

    if not settings.capital_api_key or not settings.capital_identifier or not settings.capital_password:
        print("\n❌ Missing CAPITAL_API_KEY, CAPITAL_IDENTIFIER, or CAPITAL_PASSWORD in your .env file.")
        print("   Generate an API key in the Capital.com platform under")
        print("   Settings > API integrations (2FA must be enabled first).")
        sys.exit(1)

    try:
        with CapitalComClient() as client:
            print("\n1. Testing account connection...")
            account = client.get_account_summary()
            print(f"   ✅ Connected. Account currency: {account.get('currency')}, "
                  f"balance: {account.get('balance')}")

            print("\n2. Fetching 10 recent H1 candles for EUR/USD...")
            df = client.get_candles("EUR_USD", "H1", count=10)
            print(df.to_string(index=False))

            print("\n3. Fetching 10 recent M15 candles for GBP/USD...")
            df2 = client.get_candles("GBP_USD", "M15", count=10)
            print(df2.to_string(index=False))

        print("\n✅ All checks passed. Data engine is ready.")

    except CapitalComAPIError as e:
        print(f"\n❌ Connection test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
