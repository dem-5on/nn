import ccxt
from config import config



def bybit_exchange_spot():
    """ Initialize bybit to get data"""
    exchange = ccxt.bybit({
        'apiKey': config.BYBIT_API_KEY,
        'secret': config.BYBIT_API_SECRET,
        'enableRateLimit': True,
        'options': {
            'defaultType': 'spot',
            'adjustForTimeDifference': True,
            'recvWindow': 60000
        }
    })
    exchange.set_sandbox_mode(config.BYBIT_TESTNET)
    return exchange

def bybit_exchange_linear():
    """ Initialize bybit to get data"""
    exchange = ccxt.bybit({
        'apiKey': config.BYBIT_API_KEY,
        'secret': config.BYBIT_API_SECRET,
        'enableRateLimit': True,
        'options': {
            'defaultType': 'future',
            'adjustForTimeDifference': True,
            'recvWindow': 60000
        }
    })
    exchange.set_sandbox_mode(config.BYBIT_TESTNET)
    return exchange


bybit_spot = bybit_exchange_spot()
bybit_future = bybit_exchange_linear()

# balance = bybit_spot.fetch_balance()
# print(f"Account Balance: {balance}")