import unittest
from collections import deque

from imbalance import ImbalanceBot, PAE_COUNT_5M

class Pae5mFilterTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')

    def run_check(self, values, trigger_long, trigger_short):
        pae5_hist = deque(values, maxlen=PAE_COUNT_5M)
        return self.bot._passes_pae5m_filter(pae5_hist, trigger_long, trigger_short)

    def test_long_passes_with_increasing_positive_values(self):
        self.assertTrue(self.run_check([0.1, 0.2], True, False))

    def test_long_fails_when_not_increasing(self):
        self.assertFalse(self.run_check([0.2, 0.1], True, False))

    def test_short_passes_with_decreasing_negative_values(self):
        self.assertTrue(self.run_check([-0.1, -0.2], False, True))

    def test_short_fails_when_not_decreasing(self):
        self.assertFalse(self.run_check([-0.2, -0.1], False, True))

    def test_fails_when_not_enough_values(self):
        self.assertFalse(self.run_check([0.1], True, False))

if __name__ == '__main__':
    unittest.main()
