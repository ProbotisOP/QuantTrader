from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    BINANCE_WS_BASE:   str = "wss://stream.binance.com:9443/ws"
    BINANCE_REST_BASE: str = "https://api.binance.com/api/v3"

    SYMBOL:       str = "BTCUSDT"
    SYMBOL_LOWER: str = "btcusdt"

    TF_ENTRY:     str = "5m"
    TF_EXECUTION: str = "15m"
    TF_TREND:     str = "4h"

    CANDLES_5M:  int = 500
    CANDLES_15M: int = 1000   # ~10 days for vol-derivative backtesting
    CANDLES_4H:  int = 500    # ~83 days


config = Config()
