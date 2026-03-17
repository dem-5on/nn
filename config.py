import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Configuration class for Bybit trading server"""
    
    # Bybit API Configuration
    BYBIT_API_KEY: str = os.getenv("BYBIT_API_KEY")
    # print(f"bybit api: {BYBIT_API_KEY}")

    BYBIT_API_SECRET: str = os.getenv("BYBIT_API_SECRET")
    # print(f"bybit secret: {BYBIT_API_SECRET}")

    BYBIT_TESTNET_API: str = os.getenv("BYBIT_TESTNET_API")
    # print(f"bybiy testnet api: {BYBIT_TESTNET_API}")

    BYBIT_TESTNET_SECRET: str = os.getenv("BYBIT_TESTNET_SECRET")
    # print(f"bybit testnet secret: {BYBIT_TESTNET_SECRET}")

    BYBIT_TESTNET: bool = os.getenv("BYBIT_TESTNET", "false").lower() == "true"
    # print(f"bybit testnet: {BYBIT_TESTNET}")

    # Switch to testnet credentials if in testnet mode    
    if BYBIT_TESTNET:
        BYBIT_API_KEY = BYBIT_TESTNET_API
        BYBIT_API_SECRET = BYBIT_TESTNET_SECRET

    # market type: spot, linear(futures), etc
    MARKET_TYPE: str = os.getenv("MARKET_TYPE")
      
    # News Configuration
    KEYWORDS = os.getenv('KEYWORDS', '').split(',')
    RSS_FEEDS = os.getenv('RSS_FEEDS', '').split(',')
    
# Global config instance
config = Config()
