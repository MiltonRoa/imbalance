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

from imbalance import ImbalanceBot


class FirstDerivTriggerTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')

    def test_triggers_long_when_conditions_met(self):
        hist = deque([0.1, 0.6], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, True, False)
        self.assertTrue(long)
        self.assertFalse(short)

    def test_triggers_short_when_conditions_met(self):
        hist = deque([-0.1, -0.6], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, False, True)
        self.assertFalse(long)
        self.assertTrue(short)

    def test_no_trigger_if_magnitude_too_small(self):
        hist = deque([0.1, 0.3], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, True, False)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_if_delta_too_small_long(self):
        hist = deque([0.1, 0.12], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, True, False)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_if_delta_too_small_short(self):
        hist = deque([-0.1, -0.12], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, False, True)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_when_sign_wrong(self):
        hist = deque([-0.1, -0.6], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, True, False)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_if_not_enough_values(self):
        hist = deque([0.1], maxlen=3)
        long, short = self.bot._should_trigger_first_deriv(hist, 1, True, False)
        self.assertFalse(long)
        self.assertFalse(short)


if __name__ == '__main__':
    unittest.main()
