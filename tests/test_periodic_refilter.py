import unittest
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from imbalance import ImbalanceBot


class PeriodicRefilterTests(unittest.TestCase):
    def test_calls_init_symbols(self):
        bot = ImbalanceBot('k', 's')
        bot.symbols = ['TESTUSDT']
        bot.client = SimpleNamespace()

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


if __name__ == '__main__':
    unittest.main()
