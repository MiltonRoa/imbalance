import unittest
from collections import deque
from imbalance import ImbalanceBot, MICROBREAK_LOOKBACK

class MicrobreakTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')
        self.sym = 'TESTUSDT'
        self.bot.high_history[self.sym] = deque(maxlen=10)
        self.bot.low_history[self.sym] = deque(maxlen=10)
        # two previous candles
        self.bot.high_history[self.sym].extend([1.0, 1.1])
        self.bot.low_history[self.sym].extend([0.8, 0.9])
        # current candle high/low appended as done on close
        self.bot.high_history[self.sym].append(1.2)
        self.bot.low_history[self.sym].append(0.7)

    def test_long_passes_when_close_breaks_highs(self):
        passed, hi, lo = self.bot._passes_microbreak(self.sym, 1.3, True, False)
        self.assertTrue(passed)
        self.assertEqual(hi, max(list(self.bot.high_history[self.sym])[-(MICROBREAK_LOOKBACK+1):-1]))

    def test_long_fails_when_close_not_break_highs(self):
        passed, hi, lo = self.bot._passes_microbreak(self.sym, 1.05, True, False)
        self.assertFalse(passed)

    def test_short_passes_when_close_breaks_lows(self):
        passed, hi, lo = self.bot._passes_microbreak(self.sym, 0.6, False, True)
        self.assertTrue(passed)
        self.assertEqual(lo, min(list(self.bot.low_history[self.sym])[-(MICROBREAK_LOOKBACK+1):-1]))

    def test_short_fails_when_close_not_break_lows(self):
        passed, hi, lo = self.bot._passes_microbreak(self.sym, 0.85, False, True)
        self.assertFalse(passed)

if __name__ == '__main__':
    unittest.main()
