from collections import deque
from types import ModuleType
import sys
import os

sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import ImbalanceBot, EMA_TREND_COUNT_5M


def test_calc_ema9_slope_none_when_no_hist():
    assert ImbalanceBot._calc_ema9_slope_5m(None, 1.0) is None
    assert ImbalanceBot._calc_ema9_slope_5m(
        deque([], maxlen=EMA_TREND_COUNT_5M), 1.0
    ) is None


def test_calc_ema9_slope_valid():
    hist = deque([0.2, 0.4], maxlen=EMA_TREND_COUNT_5M)
    atr = 0.5
    recent = list(hist)[-EMA_TREND_COUNT_5M:]
    expected = sum(recent) / len(recent) / atr
    assert ImbalanceBot._calc_ema9_slope_5m(hist, atr) == expected
