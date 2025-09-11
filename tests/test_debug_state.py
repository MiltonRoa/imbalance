import asyncio
import json
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from decimal import Decimal
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import (
    ImbalanceBot,
    EMA_TREND_COUNT_5M,
    EMA_TREND_COUNT_1M,
    place_futures_order_async,
    DIFF_FACTOR,
    SLOPE_THRESHOLD,
    INIT_CANDLES,
    BODY_RATIO_5M_MIN,
    CLOSE_EMA_5M_FACTOR,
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
    def test_pae_norm_5m_calculated_and_logged(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        # Valores mínimos requeridos para que _debug_state calcule PAE5
        bot.ema9_5m_d1_hist[sym] = deque(
            [0.1, 0.2], maxlen=EMA_TREND_COUNT_5M
        )
        bot.atr_values[sym] = 0.5

        recent_pae = list(bot.ema9_5m_d1_hist[sym])[-EMA_TREND_COUNT_5M:]
        expected_pae_norm_5m = sum(recent_pae) / len(recent_pae) / bot.atr_values[sym]

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(
            f"PAE_N5: {expected_pae_norm_5m:.6f}",
            printed,
        )

    def test_pae_norm_1m_not_logged(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        bot.ema9_1m_d1_hist[sym] = deque([0.1], maxlen=EMA_TREND_COUNT_1M)
        bot.atr_values_1m[sym] = 1.0

        recent_pae1 = list(bot.ema9_1m_d1_hist[sym])[-EMA_TREND_COUNT_1M:]
        recent_pae1 = [None] * (EMA_TREND_COUNT_1M - len(recent_pae1)) + recent_pae1
        expected_seq = (
            '['
            + ', '.join(
                'None' if v is None else f"{v:.6f}" for v in recent_pae1
            )
            + ']'
        )

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(
            f"PAE1: {expected_seq}",
            printed,
        )
        self.assertNotIn("PAE_N1", printed)

    def test_trend_strength_calculated_and_logged(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        bot.ema9_5m[sym] = 5.0
        bot.ema26_5m[sym] = 4.0
        bot.atr_values[sym] = 0.5

        expected_trend_strength = abs(5.0 - 4.0) / 0.5

        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)

        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(
            f"Trend: {expected_trend_strength:.6f}",
            printed,
        )
        self.assertEqual(
            bot._last_debug[sym]['trend_strength'],
            expected_trend_strength,
        )

    def test_logs_close_and_prev_high_low(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot.last_candle_high[sym] = 1.4
        bot.last_candle_low[sym] = 0.9
        with patch('builtins.print') as mock_print:
            bot._debug_state(sym, close_price=1.2)
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn('Close1m: 1.200000', printed)
        self.assertIn('PrevHigh1m: 1.400000', printed)
        self.assertIn('PrevLow1m: 0.900000', printed)

    def test_body5m_logged_and_saved(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot._last_debug[sym] = {
            'open_5m': 1.0,
            'close_5m': 1.3,
            'high_5m': 1.4,
            'low_5m': 1.0,
            'body_ratio_5m': 0.75,
        }
        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(
            f"Body5m: 0.750000/{float(BODY_RATIO_5M_MIN):.6f}",
            printed,
        )
        self.assertEqual(bot._last_debug[sym]['body_ratio_5m'], 0.75)

    def test_close_ema_5m_logged(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot._last_debug[sym] = {
            'close_ema_5m_ratio': 1.23,
            'close_ema_5m_limit': float(CLOSE_EMA_5M_FACTOR),
        }
        with patch('builtins.print') as mock_print:
            bot._debug_state(sym)
        printed = ' '.join(str(arg) for arg in mock_print.call_args[0])
        self.assertIn(
            f"CloseEMA5m: {1.23:.6f}/{float(CLOSE_EMA_5M_FACTOR):.6f}",
            printed,
        )
        self.assertEqual(bot._last_debug[sym]['close_ema_5m_ratio'], 1.23)

    def test_body_ratio_positive_with_reversed_high_low(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'

        # Ensure ATR values exist to avoid divisions by zero in limits
        bot.atr_values_1m[sym] = 1.0

        bot._debug_state(
            sym,
            close_price=2.0,
            open_price=1.0,
            high_val=0.0,
            low_val=10.0,
        )

        body_ratio = bot._last_debug[sym]["body_ratio"]
        expected = Decimal(abs(2.0 - 1.0) / abs(0.0 - 10.0))
        self.assertEqual(body_ratio, expected)
        self.assertGreater(body_ratio, Decimal("0"))

    def test_place_futures_order_async_formats_n_pae5(self):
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

        client = AsyncMock()
        client.futures_change_margin_type.return_value = None
        client.futures_change_leverage.return_value = None
        client.futures_create_order = AsyncMock(
            side_effect=[{}, {"orderId": 1}, {"orderId": 2}, {"orderId": 3}]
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
                    asyncio.run(
                        place_futures_order_async(
                            client,
                            bot,
                            sym,
                            'long',
                            entry=1.0,
                            sl=0.9,
                            tp1=1.2,
                            tp2=1.3,
                            trend_strength=0.5,
                            diff5=0.3,
                            close_ema_diff=0.1,
                            close_ema_limit=0.2,
                            close_ema_5m_ratio=1.5,
                            close_ema_5m_limit=float(CLOSE_EMA_5M_FACTOR),
                            pae_seq_1m=[0.25],
                            pae_norm_5m=0.5,
                            prev_high=1.1,
                            prev_low=0.9,
                        )
                    )

        sent_text = mock_session.data["text"]
        expected_diff5_lim = (0.3 / 0.5) * float(DIFF_FACTOR)
        self.assertIn(
            f"Diff5: {0.3:.6f}/{expected_diff5_lim:.6f}",
            sent_text,
        )
        self.assertIn(
            f"N_PAE5: {0.5:.6f}/{SLOPE_THRESHOLD:.6f}", sent_text
        )
        original_seq = [0.25]
        pae_seq = [None] * (EMA_TREND_COUNT_1M - len(original_seq)) + original_seq
        expected_seq = (
            "["
            + ", ".join(
                "None" if v is None else f"{v:.6f}" for v in pae_seq
            )
            + "]"
        )
        self.assertIn(
            f"PAE1: {expected_seq}",
            sent_text,
        )
        self.assertNotIn("N_PAE1", sent_text)
        self.assertIn(
            f"CloseEMA: {0.1:.6f}/{0.2:.6f}",
            sent_text,
        )
        self.assertIn(
            f"CloseEMA5m: {1.5:.6f}/{float(CLOSE_EMA_5M_FACTOR):.6f}",
            sent_text,
        )
        self.assertNotIn("CloseEMA: None/None", sent_text)
        self.assertNotIn("CloseEMA5m: None/None", sent_text)
        self.assertIn(
            "Close1m: 1.000000 | PrevHigh1m: 1.100000 | PrevLow1m: 0.900000",
            sent_text,
        )
        self.assertIn("Trend: 0.500000", sent_text)
        self.assertIn("TP1:", sent_text)
        self.assertIn("TP2:", sent_text)
        self.assertNotIn("FD1m", sent_text)
        self.assertNotIn("FD5m", sent_text)

    def test_place_futures_order_async_includes_prev_values(self):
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

        client = AsyncMock()
        client.futures_change_margin_type.return_value = None
        client.futures_change_leverage.return_value = None
        client.futures_create_order = AsyncMock(
            side_effect=[{}, {"orderId": 1}, {"orderId": 2}]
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
                    asyncio.run(
                        place_futures_order_async(
                            client,
                            bot,
                            sym,
                            'long',
                            entry=1.0,
                            sl=0.9,
                            tp1=1.1,
                            prev_high=1.2,
                            prev_low=0.8,
                        )
                    )

        sent_text = mock_session.data["text"]
        self.assertIn("Close1m: 1.000000", sent_text)
        self.assertIn("PrevHigh1m: 1.200000", sent_text)
        self.assertIn("PrevLow1m: 0.800000", sent_text)


if __name__ == '__main__':
    unittest.main()

