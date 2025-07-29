import unittest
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

from imbalance import ImbalanceBot, FIRST_DERIV_COUNT_1M

class FirstDerivTriggerTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')

    def test_long_trigger_requires_consecutive_increases(self):
        hist = deque([0.1, 0.2, 0.3], maxlen=FIRST_DERIV_COUNT_1M)
        long, short = self.bot._should_trigger_first_deriv(hist)
        self.assertTrue(long)
        self.assertFalse(short)

    def test_short_trigger_requires_consecutive_decreases(self):
        hist = deque([-0.1, -0.2, -0.3], maxlen=FIRST_DERIV_COUNT_1M)
        long, short = self.bot._should_trigger_first_deriv(hist)
        self.assertFalse(long)
        self.assertTrue(short)

    def test_no_trigger_if_not_enough_values(self):
        hist = deque([0.1, 0.2], maxlen=FIRST_DERIV_COUNT_1M)
        long, short = self.bot._should_trigger_first_deriv(hist)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_when_trend_breaks(self):
        hist = deque([0.1, 0.2, 0.1], maxlen=FIRST_DERIV_COUNT_1M)
        long, short = self.bot._should_trigger_first_deriv(hist)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_when_sign_wrong(self):
        hist = deque([-0.3, -0.2, -0.1], maxlen=FIRST_DERIV_COUNT_1M)
        long, short = self.bot._should_trigger_first_deriv(hist)
        self.assertFalse(long)
        self.assertFalse(short)

if __name__ == '__main__':
    unittest.main()
