import unittest
from datetime import datetime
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

from imbalance import ImbalanceBot, LOCAL_TZ


class DummyModel:
    def __init__(self, classes, proba_row):
        self.classes_ = classes
        self._proba_row = proba_row

    def predict_proba(self, _):
        return [self._proba_row]


class MLProbabilityMappingTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')
        self.sym = 'TESTUSDT'

    def _build_bar(self):
        return {
            'open': 100.0,
            'high': 101.0,
            'low': 99.5,
            'close': 100.5,
            'volume': 10.0,
            'taker_buy_base_volume': 6.0,
            'ema26_5m': 100.2,
            'atr5m': 1.5,
            'open_time_local': datetime.now(LOCAL_TZ),
        }

    def test_respects_model_class_labels(self):
        # Model reports probabilities as [LONG, SHORT]. Without the fix the bot
        # would have swapped the signals and gone SHORT.
        self.bot.ml_model = DummyModel(['LONG', 'SHORT'], [0.82, 0.18])
        bar = self._build_bar()
        signal = self.bot.get_ml_signal_for_latest_bar(
            self.sym,
            bar,
            tr_value=0.5,
            is_warmup=False,
        )
        self.assertIsNotNone(signal)
        self.assertEqual(signal['side'], 'LONG')
        self.assertAlmostEqual(signal['p_long'], 0.82)
        self.assertAlmostEqual(signal['p_short'], 0.18)


if __name__ == '__main__':
    unittest.main()
