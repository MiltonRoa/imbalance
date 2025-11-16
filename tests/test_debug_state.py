import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import (
    ImbalanceBot,
    place_futures_order_async,
)


class DummyWS:
    def __init__(self, msg):
        self.msg = msg
        self.sent = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            return self.msg
        raise StopAsyncIteration


class DebugStateTests(unittest.TestCase):
    def _place_order_and_capture_text(self, bot, sym, *, tp=1.2, atr1m=2.0):
        client = AsyncMock()
        client.futures_change_margin_type = AsyncMock(return_value=None)
        client.futures_change_leverage = AsyncMock(return_value=None)
        client.futures_create_order = AsyncMock(
            side_effect=[{}, {"orderId": 1}, {"orderId": 2}]
        )
        client.futures_position_information = AsyncMock(return_value=[])
        client.futures_leverage_bracket = AsyncMock(
            return_value=[[{"brackets": [{"initialLeverage": 30}]}]]
        )

        class MockResponse:
            status = 200

            async def text(self):
                return ""

        class MockSession:
            def __init__(self):
                self.data = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                pass

            async def post(self, url, data):
                self.data = data
                return MockResponse()

        mock_session = MockSession()

        def dummy_create_task(coro):
            coro.close()
            return None

        with patch('imbalance.aiohttp.ClientSession', return_value=mock_session, create=True):
            with patch('asyncio.create_task', side_effect=dummy_create_task):
                with patch('imbalance.Client', SimpleNamespace(SIDE_BUY='BUY', SIDE_SELL='SELL')):
                    entry_price = 1.0
                    stop_loss = 0.9
                    asyncio.run(
                        place_futures_order_async(
                            client,
                            bot,
                            sym,
                            'long',
                            entry=entry_price,
                            sl=stop_loss,
                            tp1=tp,
                            atr1m=atr1m,
                        )
                    )

        price_line = f"Entry: {entry_price:.6f}  SL: {stop_loss:.6f}  TP: {tp:.6f}"
        return mock_session.data["text"], price_line

    def test_debug_state_no_longer_logs_trend_strength(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        bot.ema9_5m[sym] = 5.0
        bot.ema26_5m[sym] = 4.0
        bot.atr_values[sym] = 0.5

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn("ATR5m: 0.500000", printed)
        self.assertNotIn("EMAAlign", printed)
        self.assertNotIn("EMA9_1m", printed)
        self.assertNotIn("EMA26_1m", printed)
        self.assertNotIn('trend_strength', bot._last_debug[sym])
        self.assertEqual(
            bot._last_debug[sym]['atr_5m'],
            bot.atr_values[sym],
        )
        self.assertNotIn('ema_alignment_state', bot._last_debug[sym])
        self.assertNotIn('diff5', bot._last_debug[sym])
        self.assertNotIn('atr_factor', bot._last_debug[sym])
        self.assertNotIn('diff_threshold', bot._last_debug[sym])

    def test_logs_close_without_trend(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        with patch('builtins.print') as mock_print:
            bot._debug_state(sym, close_price=1.2)
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn('Close1m: 1.200000', printed)
        self.assertNotIn('PrevHigh1m', printed)
        self.assertNotIn('PrevLow1m', printed)
        self.assertNotIn('Trend:', printed)


    def test_debug_state_skips_raw_ema_prints(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym, ema9_1m=1.2345, ema26_1m=2.3456)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertNotIn('EMA9_1m', printed)
        self.assertNotIn('EMA26_1m', printed)
        self.assertEqual(bot._last_debug[sym]['ema9_1m'], 1.2345)
        self.assertEqual(bot._last_debug[sym]['ema26_1m'], 2.3456)

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertNotIn('EMA9_1m', printed)
        self.assertNotIn('EMA26_1m', printed)

    def test_range_position_not_logged_anymore(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot._last_debug[sym] = {
            'range_position': 0.8,
            'range_position_threshold': 0.75,
            'range_position_direction': 'long',
        }
        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertNotIn("RangePos", printed)
        self.assertEqual(bot._last_debug[sym]['range_position'], 0.8)

    def test_place_futures_order_async_formats_message(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        # Filtros mínimos del símbolo requeridos por la función
        bot.symbol_filters = {
            sym: {
                "step_size": 0.001,
                "min_qty": 0.001,
                "precision_qty": 3,
                "tick_size": 0.01,
                "precision_price": 2,
                "min_notional": 0,
            }
        }

        atr1m = 2.0
        bot.atr_values[sym] = 0.75
        bot.ema9[sym] = 1.111111
        bot.ema26[sym] = 1.222222
        bot._last_debug[sym] = {
            'ml_features': {
                'tr_z': 0.1,
                'vol_ratio': 0.2,
                'cvd_z': -0.3,
                'dist_slow_5m': 0.4,
                'mom3': -0.5,
                'atr5m': 0.75,
                'p_long': 0.8,
                'p_short': 0.2,
            }
        }

        sent_text, price_line = self._place_order_and_capture_text(
            bot,
            sym,
            atr1m=atr1m,
        )

        self.assertIn(
            f"ATR5m: {bot.atr_values[sym]:.6f}",
            sent_text,
        )
        self.assertNotIn("Diff5:", sent_text)
        self.assertNotIn("N_PAE5", sent_text)
        self.assertNotIn("PAE1:", sent_text)
        self.assertNotIn("N_PAE1", sent_text)
        self.assertNotIn("CloseEMA", sent_text)
        self.assertNotIn("BodyRatio5m", sent_text)
        self.assertNotIn("PR:", sent_text)
        self.assertIn("Close1m: 1.000000", sent_text)
        self.assertNotIn("PrevHigh1m", sent_text)
        self.assertNotIn("PrevLow1m", sent_text)
        self.assertIn(price_line, sent_text)
        self.assertNotIn("EMA9_1m", sent_text)
        self.assertNotIn("EMA26_1m", sent_text)
        self.assertIn("ATR1m: 2.000000", sent_text)
        self.assertIn("ATR5m:", sent_text)
        self.assertNotIn("RangePos", sent_text)
        self.assertNotIn("FD1m", sent_text)
        self.assertNotIn("FD5m", sent_text)
        self.assertNotIn("Trend:", sent_text)
        self.assertIn("[ML-FEATURES] TESTUSDT |", sent_text)
        self.assertIn("p_long=0.8000", sent_text)

    def test_place_futures_order_async_formats_message_with_missing_ema_values(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        bot.symbol_filters = {
            sym: {
                "step_size": 0.001,
                "min_qty": 0.001,
                "precision_qty": 3,
                "tick_size": 0.01,
                "precision_price": 2,
                "min_notional": 0,
            }
        }

        atr1m = 1.5
        bot.atr_values[sym] = 0.5
        bot._last_debug[sym] = {
            'ml_features': {
                'tr_z': 0.05,
                'vol_ratio': 0.15,
                'cvd_z': 0.25,
                'dist_slow_5m': -0.35,
                'mom3': 0.45,
                'atr5m': 0.5,
                'p_long': 0.55,
                'p_short': 0.45,
            }
        }

        sent_text, price_line = self._place_order_and_capture_text(
            bot,
            sym,
            atr1m=atr1m,
        )

        self.assertIn(price_line, sent_text)
        self.assertNotIn("EMA9_1m", sent_text)
        self.assertNotIn("EMA26_1m", sent_text)
        self.assertIn("ATR5m:", sent_text)
        self.assertNotIn("Trend:", sent_text)
        self.assertIn("[ML-FEATURES] TESTUSDT |", sent_text)
        self.assertIn("p_short=0.4500", sent_text)

if __name__ == '__main__':
    unittest.main()

