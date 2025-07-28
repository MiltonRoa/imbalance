import unittest
from collections import deque
from imbalance import ImbalanceBot, PAE_COUNT_1M

class PaeTriggerTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')

    def test_long_trigger_requires_consecutive_increases(self):
        hist = deque([0.1, 0.2, 0.3], maxlen=PAE_COUNT_1M)
        long, short = self.bot._should_trigger_signal(hist)
        self.assertTrue(long)
        self.assertFalse(short)

    def test_short_trigger_requires_consecutive_decreases(self):
        hist = deque([-0.1, -0.2, -0.3], maxlen=PAE_COUNT_1M)
        long, short = self.bot._should_trigger_signal(hist)
        self.assertFalse(long)
        self.assertTrue(short)

    def test_no_trigger_if_not_enough_values(self):
        hist = deque([0.1, 0.2], maxlen=PAE_COUNT_1M)
        long, short = self.bot._should_trigger_signal(hist)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_when_trend_breaks(self):
        hist = deque([0.1, 0.2, 0.1], maxlen=PAE_COUNT_1M)
        long, short = self.bot._should_trigger_signal(hist)
        self.assertFalse(long)
        self.assertFalse(short)

    def test_no_trigger_when_sign_wrong(self):
        hist = deque([-0.3, -0.2, -0.1], maxlen=PAE_COUNT_1M)
        long, short = self.bot._should_trigger_signal(hist)
        self.assertFalse(long)
        self.assertFalse(short)

if __name__ == '__main__':
    unittest.main()
