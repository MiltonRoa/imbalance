import unittest
from collections import deque

from imbalance import PAE_COUNT_5M

class Pae5mFilterTests(unittest.TestCase):
    def run_check(self, values, trigger_long, trigger_short):
        pae5_hist = deque(values, maxlen=PAE_COUNT_5M)
        passed_pae5m = False
        if len(pae5_hist) >= PAE_COUNT_5M:
            slice_5m = list(pae5_hist)[-PAE_COUNT_5M:]
            if trigger_long:
                passed_pae5m = all(v > 0 for v in slice_5m)
            elif trigger_short:
                passed_pae5m = all(v < 0 for v in slice_5m)
        return passed_pae5m

    def test_long_passes_with_all_positive_values(self):
        self.assertTrue(self.run_check([0.1, 0.2], True, False))

    def test_long_fails_with_any_negative_value(self):
        self.assertFalse(self.run_check([0.1, -0.1], True, False))

    def test_short_passes_with_all_negative_values(self):
        self.assertTrue(self.run_check([-0.2, -0.3], False, True))

    def test_short_fails_with_any_positive_value(self):
        self.assertFalse(self.run_check([-0.2, 0.1], False, True))

    def test_fails_when_not_enough_values(self):
        self.assertFalse(self.run_check([0.1], True, False))

if __name__ == '__main__':
    unittest.main()
