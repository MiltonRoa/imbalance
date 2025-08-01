import unittest
from imbalance import EMA_PERIOD, PAE_COUNT_1M


def calc_pae(closes):
    """Compute PAE values using EMA9 logic from imbalance.py."""
    alpha = 2 / (EMA_PERIOD + 1)
    ema = sum(closes[:EMA_PERIOD]) / EMA_PERIOD
    ema_hist = [ema]
    for price in closes[EMA_PERIOD:]:
        ema = price * alpha + ema * (1 - alpha)
        ema_hist.append(ema)
    pae_vals = [
        ema_hist[i] - 2 * ema_hist[i - 1] + ema_hist[i - 2]
        for i in range(2, len(ema_hist))
    ]
    return pae_vals


class PaeValueTests(unittest.TestCase):
    def test_uptrend_produces_positive_pae(self):
        closes = [i * i for i in range(1, EMA_PERIOD + PAE_COUNT_1M + 10)]
        pae_vals = calc_pae(closes)
        last_vals = pae_vals[-PAE_COUNT_1M:]
        for v in last_vals:
            self.assertGreater(v, 0)

    def test_downtrend_produces_negative_pae(self):
        closes = [1000 - i * i for i in range(1, EMA_PERIOD + PAE_COUNT_1M + 10)]
        pae_vals = calc_pae(closes)
        last_vals = pae_vals[-PAE_COUNT_1M:]
        for v in last_vals:
            self.assertLess(v, 0)


if __name__ == '__main__':
    unittest.main()
