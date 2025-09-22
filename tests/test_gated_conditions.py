import unittest
import unittest.mock
import asyncio
import json
from types import ModuleType, SimpleNamespace
import sys
import os
from collections import deque
from contextlib import ExitStack
from decimal import Decimal

# Stub external deps
sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import (
    ImbalanceBot,
    EMA_PERIOD,
    INIT_CANDLES,
    ATR_PERIOD,
    BODY_RATIO_MIN,
    TREND_STRENGTH_THRESHOLD,
    TR_HISTORY_1M_MAXLEN,
    EMA_SLOPE_LOOKBACK,
)

# The PAE 5m filter has been removed; these tests verify gating without it.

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

class GatedConditionTests(unittest.TestCase):
    def _setup_bot(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        req = EMA_PERIOD
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0]*req, maxlen=INIT_CANDLES)
        history_len = INIT_CANDLES
        bot.high_history[sym] = deque([1.0] * history_len, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5] * history_len, maxlen=INIT_CANDLES)
        bot.ema9[sym] = 1.19
        bot.ema26[sym] = 1.0
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 0.8
        bot.ema9_5m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        bot.ema9_history_1m[sym] = deque(
            [0.5 + 0.1 * i for i in range(EMA_SLOPE_LOOKBACK)],
            maxlen=EMA_SLOPE_LOOKBACK + 1,
        )
        tr_window = TR_HISTORY_1M_MAXLEN
        bot.tr_history_1m[sym] = deque([1.0] * tr_window, maxlen=tr_window)
        bot.tr_history_5m[sym] = deque([0.5]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 2.0, "high": 1.1, "low": 0.6}
        bot.client = SimpleNamespace()
        return bot, sym

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def _trigger_signal(self, bot, sym):
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {
                    'k': {
                        'o': '1.0',
                        'c': '1.5',
                        'h': '1.5',
                        'l': '0.5',
                        'v': '1.2',
                        'x': True,
                    }
                },
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(
            unittest.mock.patch('imbalance.place_futures_order_async', new=lambda *a, **k: None)
        )
        self._run_reader(bot, ws, patches)

    def test_counters_skip_when_body_flat(self):
        bot, sym = self._setup_bot()
        bot.ema9[sym] = 1.21
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.3', 'c': '1.3', 'h': '1.5', 'l': '1.3', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_not_called()
        c = bot.contadores
        self.assertEqual(c['ema_alignment'], 0)
        self.assertEqual(c['ema_alignment_1m'], 0)
        self.assertEqual(c['strong'], 0)
        self.assertEqual(c['all_ok'], 0)
        self.assertNotIn('range_position', c)

    def test_signal_blocked_when_ema1m_misaligned(self):
        bot, sym = self._setup_bot()
        bot.ema26[sym] = 5.0
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_not_called()
        c = bot.contadores
        self.assertEqual(c['ema_alignment'], 1)
        self.assertEqual(c['ema_alignment_1m'], 0)
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['all_ok'], 0)
        self.assertFalse(bot._last_debug[sym]['ema_alignment_1m'])
        self.assertEqual(bot._last_debug[sym]['ema_alignment_1m_state'], 'bearish')

    def test_counters_increment_with_bullish_body(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        c = bot.contadores
        self.assertEqual(c['ema_alignment'], 1)
        self.assertEqual(c['ema_alignment_1m'], 1)
        self.assertTrue(bot._last_debug[sym]['ema_alignment'])
        self.assertTrue(bot._last_debug[sym]['ema_alignment_1m'])
        self.assertEqual(bot._last_debug[sym]['ema_alignment_state'], 'bullish')
        self.assertEqual(
            bot._last_debug[sym]['ema_alignment_1m_state'], 'bullish'
        )
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['anti_tarde'], 1)
        self.assertTrue(bot._last_debug[sym]['passed_anti_tarde'])
        self.assertLessEqual(
            bot._last_debug[sym]['anti_tarde_distance'],
            bot._last_debug[sym]['anti_tarde_threshold'],
        )
        self.assertEqual(c['all_ok'], 1)
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        atr = bot.atr_values[sym]
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        if expected_trend_strength >= 0.8:
            expected_sl = 1.5 - atr * 2.0
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = 1.5 + atr * 1.4
        else:
            expected_sl = 1.5 - atr * 1.8
            expected_tp1 = 1.5 + atr * 1.3
            expected_tp2 = None
        expected_body = 1.5 - 1.0
        expected_atr1m = bot.atr_values_1m[sym]
        expected_body_ratio = Decimal('0.5')
        self.assertNotIn('volume_threshold', bot._last_debug[sym])
        self.assertNotIn('volume_filter_applied', bot._last_debug[sym])
        self.assertNotIn('range_position', bot._last_debug[sym])
        mock_place.assert_called_once()
        args, kwargs = mock_place.call_args
        self.assertEqual(
            args,
            (
                bot.client,
                bot,
                sym,
                "long",
                1.5,
                expected_sl,
                expected_tp1,
                expected_tp2,
            ),
        )
        self.assertEqual(
            kwargs,
            {
                'trend_strength': expected_trend_strength,
                'body': expected_body,
                'body_ratio': expected_body_ratio,
                'atr1m': expected_atr1m,
            },
        )
        self.assertNotIn('range_position', kwargs)

    def test_long_signal_not_blocked_by_previous_range_condition(self):
        bot, sym = self._setup_bot()
        bot.closes_history[sym] = deque(
            [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.97],
            maxlen=INIT_CANDLES,
        )
        tr_window = TR_HISTORY_1M_MAXLEN
        bot.tr_history_1m[sym] = deque([1.0] * tr_window, maxlen=tr_window)
        bot.atr_values_1m[sym] = sum(bot.tr_history_1m[sym]) / len(
            bot.tr_history_1m[sym]
        )
        bot.ema26[sym] = 0.2
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {
                    'k': {
                        'o': '0.3',
                        'c': '1.0',
                        'h': '1.2',
                        'l': '0.5',
                        'v': '1.2',
                        'x': True,
                    }
                },
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        self.assertNotIn('range_position', bot._last_debug[sym])
        c = bot.contadores
        self.assertEqual(c['all_ok'], 1)

    def test_long_not_blocked_by_1m_trend(self):
        bot, sym = self._setup_bot()
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {
                    'k': {
                        'o': '1.0',
                        'c': '1.5',
                        'h': '1.5',
                        'l': '0.5',
                        'v': '1.2',
                        'x': True,
                    }
                },
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(
            unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place)
        )
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        _, kwargs = mock_place.call_args
        self.assertNotIn('range_position', kwargs)
        self.assertNotIn('range_position_threshold', kwargs)

    def test_short_not_blocked_by_1m_trend(self):
        bot, sym = self._setup_bot()
        bot.ema9_history_1m[sym] = deque(
            [1.6 - 0.1 * i for i in range(EMA_SLOPE_LOOKBACK)],
            maxlen=EMA_SLOPE_LOOKBACK + 1,
        )
        bot.ema9_5m[sym] = 0.85
        bot.ema26_5m[sym] = 1.2
        bot.ema9_5m_hist[sym] = deque([1.5, 0.85], maxlen=2)
        bot.ema9[sym] = 0.6
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 0.6, "high": 1.1, "low": 0.5}
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {
                    'k': {
                        'o': '1.5',
                        'c': '0.5',
                        'h': '1.5',
                        'l': '0.5',
                        'v': '1.2',
                        'x': True,
                    }
                },
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(
            unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place)
        )
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        args, kwargs = mock_place.call_args
        atr = bot.atr_values[sym]
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        expected_sl = 0.5 + atr * 1.8
        weak_market_tp_multiplier = 1.3  # TP único ajustado a 1.3×ATR en mercados débiles
        expected_tp1 = 0.5 - atr * weak_market_tp_multiplier
        self.assertLess(expected_trend_strength, float(TREND_STRENGTH_THRESHOLD))
        self.assertEqual(
            args,
            (
                bot.client,
                bot,
                sym,
                "short",
                0.5,
                expected_sl,
                expected_tp1,
                None,
            ),
        )
        self.assertAlmostEqual(kwargs['trend_strength'], expected_trend_strength)
        self.assertNotIn('range_position', kwargs)
        self.assertNotIn('range_position_threshold', kwargs)

    def test_long_blocked_when_ema_decreases(self):
        bot, sym = self._setup_bot()
        bot.ema9_5m[sym] = 0.7
        bot.ema26_5m[sym] = 0.9
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}},
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_not_called()
        self.assertEqual(bot.contadores['ema_alignment'], 0)
        self.assertEqual(bot.contadores['strong'], 1)

    def test_short_blocked_when_ema_increases(self):
        bot, sym = self._setup_bot()
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 1.0
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.5', 'c': '0.8', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}},
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_not_called()
        self.assertEqual(bot.contadores['ema_alignment'], 0)
        self.assertEqual(bot.contadores['strong'], 1)

    def test_long_allows_entry_with_small_ema_alignment(self):
        bot, sym = self._setup_bot()
        bot.ema26_5m[sym] = 1.0
        bot.ema9_5m[sym] = 1.01  # Diff smaller than the previous ATR-based gate
        bot.ema9_5m_hist[sym] = deque([1.0, 1.01], maxlen=2)
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}},
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        self.assertEqual(bot.contadores['ema_alignment'], 1)
        self.assertTrue(bot._last_debug[sym]['ema_alignment'])
        self.assertEqual(bot._last_debug[sym]['ema_alignment_state'], 'bullish')

    def test_short_allows_entry_with_small_ema_alignment(self):
        bot, sym = self._setup_bot()
        bot.ema9_history_1m[sym] = deque(
            [1.6 - 0.1 * i for i in range(EMA_SLOPE_LOOKBACK)],
            maxlen=EMA_SLOPE_LOOKBACK + 1,
        )
        bot.ema26_5m[sym] = 1.0
        bot.ema9_5m[sym] = 0.99
        bot.ema9_5m_hist[sym] = deque([1.1, 0.99], maxlen=2)
        bot.ema9[sym] = 0.6
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 0.6, "high": 1.1, "low": 0.5}
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.5', 'c': '0.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}},
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        self.assertEqual(bot.contadores['ema_alignment'], 1)
        self.assertTrue(bot._last_debug[sym]['ema_alignment'])
        self.assertEqual(bot._last_debug[sym]['ema_alignment_state'], 'bearish')

    def test_long_fails_when_body_below_threshold(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.27', 'c': '1.3', 'h': '1.3', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)


    def test_long_fails_when_body_negative(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.5', 'c': '1.3', 'h': '1.5', 'l': '0.4', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)

    def test_long_fails_when_body_ratio_below_min(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.6', 'h': '5.0', 'l': '0.4', 'v': '1.2', 'x': True}}})
        body_ratio = Decimal(abs(1.6 - 1.0) / (5.0 - 0.4))
        self.assertLess(body_ratio, BODY_RATIO_MIN)
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)
        mock_place.assert_not_called()

    def test_long_allows_when_body_ratio_above_min(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.6', 'h': '1.65', 'l': '0.6', 'v': '1.2', 'x': True}}})
        body_ratio = Decimal(abs(1.6 - 1.0) / (1.65 - 0.6))
        self.assertGreaterEqual(body_ratio, BODY_RATIO_MIN)
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 1)
        mock_place.assert_called_once()

    def test_signal_sent_even_when_recent_5m_body_was_small(self):
        bot, sym = self._setup_bot()
        # Configure a previous 5m candle with a very small body ratio.
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 1.05, "high": 1.4, "low": 0.5}
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}},
            }
        )
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()
        self.assertNotIn('body_ratio_5m', bot._last_debug[sym])

    def test_log_counters_omits_removed_body5_counter(self):
        bot, sym = self._setup_bot()
        bot.contadores['ema_alignment'] = 3
        bot.contadores['strong'] = 5
        bot.contadores['all_ok'] = 4
        bot.contadores['timestamp'] = 123
        with unittest.mock.patch('builtins.print') as mock_print:
            bot._log_counters(sym)
        self.assertEqual(bot.contadores['timestamp'], 0)
        printed_line = mock_print.call_args_list[1][0][0]
        self.assertNotIn('Body5', printed_line)
        self.assertNotIn('Vol', printed_line)
        self.assertIn('EMAAlign: 3', printed_line)
        self.assertIn('Strong: 5', printed_line)
        self.assertNotIn('RangePos', printed_line)
        self.assertIn('AllOk: 4', printed_line)
        self.assertNotIn('Break:', printed_line)
        self.assertNotIn('PR:', printed_line)
        self.assertNotIn('Trend1', printed_line)

    def test_reader_body_ratio_positive_with_inverted_high_low(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m',
                          'data': {'k': {'o': '1.0', 'c': '2.0', 'h': '0.0', 'l': '10.0', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        body_ratio = bot._last_debug[sym]['body_ratio']
        expected = Decimal(abs(2.0 - 1.0) / abs(0.0 - 10.0))
        self.assertEqual(body_ratio, expected)
        self.assertGreater(body_ratio, Decimal('0'))

    def test_timestamp_counter_increment_and_reset(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m',
                          'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.9', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(
            bot,
            '_debug_state',
            lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
        ))

        def noop(*a, **k):
            pass

        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))

        calls = []

        def fake_log_counters(s):
            calls.append(bot.contadores['timestamp'])
            bot.reset_counters(['timestamp'])

        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters', fake_log_counters))

        self._run_reader(bot, ws, patches)

        self.assertGreaterEqual(len(calls), 1)
        self.assertEqual(calls[0], 1)
        self.assertEqual(bot.contadores['timestamp'], 0)

if __name__ == '__main__':
    unittest.main()
