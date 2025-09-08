import unittest
import asyncio
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from imbalance import ImbalanceBot, INIT_CANDLES


class PeriodicRefilterTests(unittest.TestCase):
    def test_updates_debug_from_closed_candles(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot.symbols = [sym]
        bot.high_history_5m[sym] = deque(maxlen=INIT_CANDLES)
        bot.low_history_5m[sym] = deque(maxlen=INIT_CANDLES)

        closed_ts = int(time.time() * 1000) - 1
        kl_5m = [[0, '1.0', '1.3', '0.7', '1.2', '0', closed_ts]]
        bot.client = SimpleNamespace(futures_klines=AsyncMock(return_value=kl_5m))

        async def run():
            with patch.object(bot, '_init_symbols', AsyncMock()) as mock_init, patch(
                'imbalance.asyncio.sleep',
                new=AsyncMock(side_effect=[None, asyncio.CancelledError]),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await bot._periodic_refilter()
            return mock_init

        mock_init = asyncio.run(run())
        mock_init.assert_awaited()

        self.assertEqual(bot._last_debug[sym]['open_5m'], 1.0)
        self.assertEqual(bot._last_debug[sym]['close_5m'], 1.2)
        self.assertEqual(bot._last_debug[sym]['high_5m'], 1.3)
        self.assertEqual(bot._last_debug[sym]['low_5m'], 0.7)
        self.assertIn('body_ratio_5m', bot._last_debug[sym])
        self.assertAlmostEqual(bot._last_debug[sym]['body_ratio_5m'], 1/3, places=6)


if __name__ == '__main__':
    unittest.main()
