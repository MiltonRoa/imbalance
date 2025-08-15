import unittest
from collections import deque
from unittest.mock import patch

from imbalance import ImbalanceBot, FIRST_DERIV_COUNT_1M, EMA_TREND_COUNT_5M


class DebugStateTests(unittest.TestCase):
    def test_pae_norm_calculated_and_logged(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        # Setup histories needed by _debug_state
        bot.first_deriv_history[sym] = deque(
            [0.4] * FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M
        )
        bot.closes_history[sym] = deque([1.0, 1.1, 1.2], maxlen=3)
        bot.volume_history[sym] = deque([1.0], maxlen=20)
        bot.last_volume[sym] = 1.0
        bot.atr_values_1m[sym] = 0.2

        bot.ema9_5m_d1_hist[sym] = deque(
            [0.1, 0.2], maxlen=EMA_TREND_COUNT_5M
        )
        bot.atr_values[sym] = 0.5

        expected_pae_norm = bot.first_deriv_history[sym][-1] / bot.atr_values_1m[sym]
        expected_pae_norm_5m = bot.ema9_5m_d1_hist[sym][-1] / bot.atr_values[sym]
        expected_pae5_str = ", ".join(
            f"{v:.6f}" for v in list(bot.ema9_5m_d1_hist[sym])[-EMA_TREND_COUNT_5M:]
        )

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        # Ensure pae_norm stored for later use
        self.assertAlmostEqual(
            bot._last_debug[sym]['pae_norm'], expected_pae_norm
        )

        # Verify printed output includes the normalized value
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(f"PAE_N: {expected_pae_norm:.6f}", printed)
        self.assertIn(
            f"PAE_N5: {expected_pae_norm_5m:.6f}",
            printed,
        )
        self.assertIn(
            f"PAE5: {expected_pae5_str} (N={EMA_TREND_COUNT_5M})",
            printed,
        )


if __name__ == '__main__':
    unittest.main()

