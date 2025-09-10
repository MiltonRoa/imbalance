import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from imbalance import ImbalanceBot, INIT_CANDLES, CLOSE_EMA_5M_FACTOR


class InitSymbolsCloseEMATests(unittest.TestCase):
    def test_precomputes_close_ema_debug_values(self):
        bot = ImbalanceBot('k', 's')

        sym = 'AAAUSDT'
        ticker_data = [{'symbol': sym, 'quoteVolume': '1000'}]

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
            futures_ticker=AsyncMock(return_value=ticker_data),
            futures_klines=AsyncMock(side_effect=fake_futures_klines),
        )

        asyncio.run(bot._init_symbols())

        self.assertEqual(bot._last_debug[sym]['close_ema_diff'], 0.0)
        self.assertEqual(bot._last_debug[sym]['close_ema_limit'], 0.0)
        self.assertEqual(bot._last_debug[sym]['body_ratio_5m'], 0.0)

        self.assertIn('close_ema_5m_ratio', bot._last_debug[sym])
        self.assertIn('close_ema_5m_limit', bot._last_debug[sym])
        self.assertEqual(bot._last_debug[sym]['close_ema_5m_ratio'], 0.0)
        self.assertEqual(
            bot._last_debug[sym]['close_ema_5m_limit'], float(CLOSE_EMA_5M_FACTOR)
        )


if __name__ == '__main__':
    unittest.main()
