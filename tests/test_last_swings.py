import unittest

from imbalance import ImbalanceBot


class LastSwingsTests(unittest.TestCase):
    def test_defaults_to_extremes_when_none(self):
        bot = ImbalanceBot('k', 's')
        highs = [1, 2, 3, 4, 5, 6]
        lows = [1, 2, 3, 4, 5, 6]
        swing_high, swing_low = bot._last_swings(highs, lows, lookback=6)
        self.assertEqual(swing_high, max(highs[-6:]))
        self.assertEqual(swing_low, min(lows[-6:]))

    def test_extreme_only_for_missing_swing(self):
        bot = ImbalanceBot('k', 's')
        highs = [1, 2, 5, 3, 4, 3, 2]
        lows = [1, 2, 3, 4, 5, 6, 7]
        swing_high, swing_low = bot._last_swings(highs, lows, lookback=7)
        self.assertEqual(swing_high, 5)
        self.assertEqual(swing_low, min(lows[-7:]))


if __name__ == '__main__':
    unittest.main()
