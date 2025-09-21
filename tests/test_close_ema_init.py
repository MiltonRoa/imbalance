import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import (
    ImbalanceBot,
    INIT_CANDLES,
)


class InitSymbolsRangeTests(unittest.TestCase):
    def test_init_symbols_does_not_store_range_position(self):
        bot = ImbalanceBot('k', 's')

        sym = 'AAAUSDT'
        bot.symbol_filters = {sym: {}}

        kline_5m_60 = [[0, '1.0', '1.0', '1.0', '1.0', '0', 0] for _ in range(60)]
        kline_1m = [[0, '1.0', '1.0', '1.0', '1.0', '1.0', 0] for _ in range(INIT_CANDLES)]
        kline_5m_3 = [[0, '1.0', '1.0', '1.0', '1.0', '0', 0] for _ in range(3)]

        async def fake_futures_klines(symbol, interval, limit):
            if interval == '5m' and limit == 60:
                return kline_5m_60
            if interval == '1m':
                return kline_1m
            if interval == '5m' and limit == 3:
                return kline_5m_3
            raise AssertionError('Unexpected params')

        bot.client = SimpleNamespace(
            futures_klines=AsyncMock(side_effect=fake_futures_klines),
        )

        with patch('imbalance.FIXED_SYMBOLS', [sym]):
            asyncio.run(bot._init_symbols())

        debug = bot._last_debug[sym]
        self.assertNotIn('range_position', debug)
        self.assertNotIn('range_position_threshold', debug)
        self.assertNotIn('range_position_direction', debug)
        self.assertIn('open_5m', debug)
        self.assertIn('close_5m', debug)

    def test_preloads_debug_values_without_range_long(self):
        bot = ImbalanceBot('k', 's')

        sym = 'LONGUSDT'
        bot.symbol_filters = {sym: {}}

        kline_5m_60 = [[0, '1.0', '2.0', '1.0', '1.5', '0', 0] for _ in range(60)]
        kline_5m_3 = [[0, '1.0', '2.0', '1.0', '1.5', '0', 0] for _ in range(3)]

        kline_1m = []
        for _ in range(INIT_CANDLES - 1):
            kline_1m.append([0, '1.0', '5.0', '1.0', '3.0', '1.0', 0])
        kline_1m.append([0, '1.0', '10.0', '0.0', '10.0', '1.0', 0])

        async def fake_futures_klines(symbol, interval, limit):
            if interval == '5m' and limit == 60:
                return kline_5m_60
            if interval == '1m':
                return kline_1m
            if interval == '5m' and limit == 3:
                return kline_5m_3
            raise AssertionError('Unexpected params')

        bot.client = SimpleNamespace(
            futures_klines=AsyncMock(side_effect=fake_futures_klines),
        )

        with patch('imbalance.FIXED_SYMBOLS', [sym]):
            asyncio.run(bot._init_symbols())

        debug = bot._last_debug[sym]
        self.assertNotIn('range_position', debug)
        self.assertIn('open_5m', debug)
        self.assertIn(sym, bot.ema9)

    def test_preloads_debug_values_without_range_short(self):
        bot = ImbalanceBot('k', 's')

        sym = 'SHORTUSDT'
        bot.symbol_filters = {sym: {}}

        kline_5m_60 = [[0, '1.0', '2.0', '1.0', '1.5', '0', 0] for _ in range(60)]
        kline_5m_3 = [[0, '1.0', '2.0', '1.0', '1.5', '0', 0] for _ in range(3)]

        kline_1m = []
        for _ in range(INIT_CANDLES - 1):
            kline_1m.append([0, '1.0', '6.0', '1.0', '3.0', '1.0', 0])
        kline_1m.append([0, '1.0', '10.0', '0.0', '0.5', '1.0', 0])

        async def fake_futures_klines(symbol, interval, limit):
            if interval == '5m' and limit == 60:
                return kline_5m_60
            if interval == '1m':
                return kline_1m
            if interval == '5m' and limit == 3:
                return kline_5m_3
            raise AssertionError('Unexpected params')

        bot.client = SimpleNamespace(
            futures_klines=AsyncMock(side_effect=fake_futures_klines),
        )

        with patch('imbalance.FIXED_SYMBOLS', [sym]):
            asyncio.run(bot._init_symbols())

        debug = bot._last_debug[sym]
        self.assertNotIn('range_position', debug)
        self.assertIn('open_5m', debug)


if __name__ == '__main__':
    unittest.main()
