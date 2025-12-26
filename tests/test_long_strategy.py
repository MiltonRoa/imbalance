import os
import sys
import time
from collections import deque
from datetime import datetime
from types import ModuleType

sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import (  # noqa: E402
    FEATURE_ATR5M_Z_MIN_PERIODS,
    FEATURE_ATR5M_Z_WINDOW,
    FEATURE_COLS,
    ImbalanceBot,
    LOCAL_TZ,
)


class DummyModel:
    def __init__(self, proba_row):
        self.proba_row = proba_row
        self.classes_ = [0, 1]

    def predict_proba(self, _):
        return [self.proba_row]


class WrappedModel(dict):
    def __init__(self, inner):
        super().__init__()
        self["model"] = inner


def _base_bot(sym='TESTUSDT'):
    bot = ImbalanceBot('k', 's')
    bot.symbols = [sym]
    bot.atr_values[sym] = 2.0
    bot.atr_values_1m[sym] = 1.0
    bot.atr5m_history[sym] = deque(
        [1.0 + 0.001 * i for i in range(FEATURE_ATR5M_Z_MIN_PERIODS)],
        maxlen=FEATURE_ATR5M_Z_WINDOW,
    )
    bot.ema26_5m_hist_1m[sym] = deque(
        [98.0 + 0.1 * i for i in range(16)], maxlen=40
    )
    bot.volume_history[sym] = deque([1.0] * 20, maxlen=40)
    bot.cvd_history[sym] = deque([0.0, 0.5], maxlen=200)
    bot.cvd_cumulative[sym] = 0.5
    bot.body_pct_history[sym] = deque(maxlen=10)
    bot.wick_balance_history[sym] = deque(maxlen=10)
    bot.closes_history[sym] = deque([99, 100, 101], maxlen=120)
    bot.ema9[sym] = 100.0
    bot.ema26[sym] = 99.5
    bot.last_signal_time[sym] = 0
    return bot


def test_generates_long_signal_when_conditions_met():
    sym = 'TESTUSDT'
    bot = _base_bot(sym)
    bot.ml_model_long = DummyModel([0.05, 0.95])
    bot._last_debug[sym] = {'ema9_prev': 99.5, 'ema26_prev': 99.0}
    bar = {
        'open': 101.0,
        'high': 102.0,
        'low': 100.5,
        'close': 102.0,
        'volume': 3.0,
        'taker_buy_base_volume': 2.5,
        'ema26_5m': 99.0,
        'atr5m': 2.0,
        'open_time_local': datetime.now(LOCAL_TZ),
    }

    signal = bot.get_ml_signal_for_latest_bar(sym, bar, tr_value=1.0, is_warmup=False)

    assert signal is not None
    assert signal['side'] == 'LONG'
    assert signal['tp_price'] == signal['entry_price'] + bot.atr_values[sym] * 1.5
    assert set(FEATURE_COLS).issubset(set(bot._last_debug[sym]['ml_features'].keys()))


def test_respects_rate_limit_and_active_trade():
    sym = 'TESTUSDT'
    bot = _base_bot(sym)
    bot.ml_model_long = DummyModel([0.1, 0.9])
    bot._last_debug[sym] = {'ema9_prev': 99.5, 'ema26_prev': 99.0}
    bar = {
        'open': 101.0,
        'high': 102.0,
        'low': 100.5,
        'close': 102.0,
        'volume': 3.0,
        'taker_buy_base_volume': 2.5,
        'ema26_5m': 99.0,
        'atr5m': 2.0,
        'open_time_local': datetime.now(LOCAL_TZ),
    }

    bot.last_signal_time[sym] = time.time()
    assert bot.get_ml_signal_for_latest_bar(sym, bar, tr_value=1.0, is_warmup=False) is None

    bot.last_signal_time[sym] = 0
    bot.active_trades[sym] = {'dummy': True}
    assert bot.get_ml_signal_for_latest_bar(sym, bar, tr_value=1.0, is_warmup=False) is None


def test_predict_probability_handles_wrapped_model():
    bot = _base_bot()
    wrapped = WrappedModel(DummyModel([0.3, 0.7]))
    proba = bot._predict_probability(wrapped, [0.0] * len(FEATURE_COLS), FEATURE_COLS)

    assert proba == 0.7
