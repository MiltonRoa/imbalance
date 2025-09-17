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
    EMA_TREND_COUNT_5M,
    BODY_LIMIT_ATR_FACTOR,
    BODY_LIMIT_ATR_FACTOR_MAX,
    BODY_RATIO_MIN,
    BODY_RATIO_5M_MIN,
    DIFF_FACTOR,
    MIN_VOLUME_HISTORY,
    CLOSE_EMA_ATR_FACTOR,
    CLOSE_EMA_5M_FACTOR,
    VOLUME_WINDOW,
    VOLUME_PERCENTILE,
    PROGRESS_RATIO_LOOKBACK,
    PROGRESS_RATIO_THRESHOLD,
    _calc_percentile,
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
        bot.high_history[sym] = deque([1.0]*3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5]*3, maxlen=INIT_CANDLES)
        bot.ema9[sym] = 1.19
        bot.ema26[sym] = 5.0
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 0.8
        bot.ema9_5m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [0.2, 0.2], maxlen=EMA_TREND_COUNT_5M
        )
        bot.ema9_1m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        tr_window = max(ATR_PERIOD, PROGRESS_RATIO_LOOKBACK)
        bot.tr_history_1m[sym] = deque([1.0]*tr_window, maxlen=tr_window)
        bot.tr_history_5m[sym] = deque([0.5]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.volume_history[sym] = deque(
            [1.0]*40 + [2.0]*10, maxlen=VOLUME_WINDOW
        )
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
        bot.last_volume[sym] = 1.2
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 2.0, "high": 1.1, "low": 0.6}
        bot.last_candle_high[sym] = 1.4
        bot.last_candle_low[sym] = 0.9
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

    def test_counters_skip_without_break(self):
        bot, sym = self._setup_bot()
        bot.ema9[sym] = 1.21
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.3', 'c': '1.4', 'h': '1.5', 'l': '1.3', 'v': '1.2', 'x': True}}})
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
        self.assertEqual(c['break'], 0)
        self.assertEqual(c['diff'], 0)
        self.assertEqual(c['strong'], 0)
        self.assertEqual(c['volume'], 0)
        self.assertEqual(c['trend5'], 0)
        self.assertEqual(c['body5'], 0)
        self.assertEqual(c['close_ema'], 0)
        self.assertEqual(c['close_ema_5m'], 0)
        self.assertEqual(c['progress_ratio'], 0)
        self.assertEqual(c['all_ok'], 0)

    def test_counters_increment_with_break(self):
        bot, sym = self._setup_bot()
        expected_prev_high = bot.last_candle_high[sym]
        expected_prev_low = bot.last_candle_low[sym]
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
        self.assertEqual(c['break'], 1)
        self.assertEqual(c['diff'], 1)
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['volume'], 1)
        self.assertEqual(c['trend5'], 1)
        self.assertEqual(c['body5'], 1)
        self.assertEqual(c['close_ema'], 1)
        self.assertEqual(c['close_ema_5m'], 1)
        self.assertEqual(c['progress_ratio'], 1)
        self.assertEqual(c['all_ok'], 1)
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        atr = bot.atr_values[sym]
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        if expected_trend_strength >= 0.8:
            expected_sl = 1.5 - atr * 1.2
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = 1.5 + atr * 1.6
        else:
            expected_sl = 1.5 - atr * 1.0
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = None
        recent_pae = list(bot.ema9_5m_d1_hist[sym])[-EMA_TREND_COUNT_5M:]
        expected_pae_norm_5m = sum(recent_pae) / len(recent_pae) / bot.atr_values[sym]
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_body = 1.5 - 1.0
        expected_volume = bot.last_volume[sym]
        expected_body_limit = float(BODY_LIMIT_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_body_limit_max = (
            float(BODY_LIMIT_ATR_FACTOR_MAX) * bot.atr_values_1m[sym]
        )
        expected_atr1m = bot.atr_values_1m[sym]
        expected_body_ratio = Decimal('0.5')
        expected_close_ema_diff = abs(1.5 - bot.ema9[sym])
        expected_close_ema_limit = float(CLOSE_EMA_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_close_ema_5m_ratio = abs(
            bot.last_oc_5m[sym]['close'] - bot.ema9_5m[sym]
        ) / bot.atr_values[sym]
        expected_close_ema_5m_limit = float(CLOSE_EMA_5M_FACTOR)
        expected_body_ratio_5m = abs(
            bot.last_oc_5m[sym]['close'] - bot.last_oc_5m[sym]['open']
        ) / abs(
            bot.last_oc_5m[sym]['high'] - bot.last_oc_5m[sym]['low']
        )
        closes_list = list(bot.closes_history[sym])
        atr_window_vals = list(bot.tr_history_1m[sym])[-PROGRESS_RATIO_LOOKBACK:]
        expected_progress_ratio = (
            closes_list[-1] - closes_list[-(PROGRESS_RATIO_LOOKBACK + 1)]
        ) / (sum(atr_window_vals) / len(atr_window_vals))
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertGreaterEqual(expected_volume, expected_threshold)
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
                'diff5': expected_diff5,
                'volume': expected_volume,
                'volume_threshold': expected_threshold,
                'body': expected_body,
                'body_limit': expected_body_limit,
                'body_limit_max': expected_body_limit_max,
                'body_ratio': expected_body_ratio,
                'body_ratio_5m': expected_body_ratio_5m,
                'atr1m': expected_atr1m,
                'close_ema_diff': expected_close_ema_diff,
                'close_ema_limit': expected_close_ema_limit,
                'close_ema_5m_ratio': expected_close_ema_5m_ratio,
                'close_ema_5m_limit': expected_close_ema_5m_limit,
                'pae_norm_5m': expected_pae_norm_5m,
                'progress_ratio': expected_progress_ratio,
                'progress_ratio_threshold': PROGRESS_RATIO_THRESHOLD,
                'prev_high': expected_prev_high,
                'prev_low': expected_prev_low,
            },
        )
        self.assertNotIn('pae_norm_1m', kwargs)

    def test_signal_blocked_when_progress_ratio_below_threshold(self):
        bot, sym = self._setup_bot()
        tr_window = max(ATR_PERIOD, PROGRESS_RATIO_LOOKBACK)
        bot.tr_history_1m[sym] = deque([2.0] * tr_window, maxlen=tr_window)
        bot.atr_values_1m[sym] = 2.0
        bot.last_candle_high[sym] = 1.2
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {
                    'k': {
                        'o': '1.0',
                        'c': '1.9',
                        'h': '3.0',
                        'l': '1.0',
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
        mock_place.assert_not_called()
        progress_ratio = bot._last_debug[sym]['progress_ratio']
        self.assertLess(progress_ratio, PROGRESS_RATIO_THRESHOLD)
        c = bot.contadores
        self.assertEqual(c['progress_ratio'], 0)
        self.assertEqual(c['all_ok'], 0)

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
        self.assertEqual(bot.contadores['trend5'], 1)
        mock_place.assert_called_once()

    def test_short_not_blocked_by_1m_trend(self):
        bot, sym = self._setup_bot()
        bot.ema9_5m[sym] = 0.8
        bot.ema26_5m[sym] = 1.2
        bot.ema9_5m_hist[sym] = deque([1.5, 1.0], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [-0.5, -0.5], maxlen=EMA_TREND_COUNT_5M
        )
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
        self.assertEqual(bot.contadores['trend5'], 1)
        mock_place.assert_called_once()

    def test_long_blocked_when_ema_decreases(self):
        bot, sym = self._setup_bot()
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
        self.assertEqual(bot.contadores['break'], 1)

    def test_short_blocked_when_ema_increases(self):
        bot, sym = self._setup_bot()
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
        self.assertEqual(bot.contadores['break'], 1)

    def test_diff_very_large_allows_entry(self):
        bot, sym = self._setup_bot()
        atr5 = bot.atr_values[sym]
        diff_exceeds = atr5 * float(DIFF_FACTOR) * 5
        bot.ema9_5m[sym] = bot.ema26_5m[sym] + diff_exceeds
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
        self.assertEqual(bot.contadores['diff'], 1)

    def test_volume_filter_skipped_without_history(self):
        bot, sym = self._setup_bot()
        bot.volume_history[sym] = deque(
            [1.0] * (MIN_VOLUME_HISTORY - 2), maxlen=VOLUME_WINDOW
        )
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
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
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_volume = bot.last_volume[sym]
        c = bot.contadores
        self.assertEqual(c['volume'], 1)
        self.assertEqual(c['all_ok'], 1)
        self.assertFalse(bot._last_debug[sym]['volume_filter_applied'])
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertGreater(expected_volume, expected_threshold)
        mock_place.assert_called_once()

    def test_volume_filter_blocks_when_below_limit(self):
        bot, sym = self._setup_bot()
        bot.volume_history[sym] = deque([2.0] * VOLUME_WINDOW, maxlen=VOLUME_WINDOW)
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.0', 'x': True}},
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
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_volume = bot.last_volume[sym]
        c = bot.contadores
        self.assertEqual(c['volume'], 0)
        self.assertEqual(c['all_ok'], 0)
        self.assertTrue(bot._last_debug[sym]['volume_filter_applied'])
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertLess(expected_volume, expected_threshold)
        mock_place.assert_not_called()

    def test_close_far_from_ema_blocks_entry(self):
        bot, sym = self._setup_bot()
        msg = json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': '1.0', 'c': '2.5', 'h': '2.6', 'l': '0.5', 'v': '1.2', 'x': True}},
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
        diff = bot._last_debug[sym]['close_ema_diff']
        limit = bot._last_debug[sym]['close_ema_limit']
        self.assertGreater(diff, limit)
        self.assertEqual(bot.contadores['close_ema'], 0)
        self.assertEqual(bot.contadores['close_ema_5m'], 1)

    def test_long_rejected_on_downtrend(self):
        bot, sym = self._setup_bot()
        bot.ema9_5m_hist[sym] = deque([1.5, 1.0], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [-0.5, -0.5], maxlen=EMA_TREND_COUNT_5M
        )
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
        self.assertEqual(bot.contadores['trend5'], 0)
        self.assertEqual(bot.contadores['close_ema_5m'], 1)
        mock_place.assert_not_called()

    def test_long_allows_on_uptrend(self):
        bot, sym = self._setup_bot()
        expected_prev_high = bot.last_candle_high[sym]
        expected_prev_low = bot.last_candle_low[sym]
        bot.ema9_5m_hist[sym] = deque([1.5, 2.0], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [0.5, 0.5], maxlen=EMA_TREND_COUNT_5M
        )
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
        self.assertEqual(bot.contadores['trend5'], 1)
        self.assertEqual(bot.contadores['close_ema_5m'], 1)
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        atr = bot.atr_values[sym]
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        if expected_trend_strength >= 0.8:
            expected_sl = 1.5 - atr * 1.2
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = 1.5 + atr * 1.6
        else:
            expected_sl = 1.5 - atr * 1.0
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = None
        recent_pae = list(bot.ema9_5m_d1_hist[sym])[-EMA_TREND_COUNT_5M:]
        expected_pae_norm_5m = sum(recent_pae) / len(recent_pae) / bot.atr_values[sym]
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_body = 1.5 - 1.0
        expected_volume = bot.last_volume[sym]
        expected_body_limit = float(BODY_LIMIT_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_body_limit_max = (
            float(BODY_LIMIT_ATR_FACTOR_MAX) * bot.atr_values_1m[sym]
        )
        expected_atr1m = bot.atr_values_1m[sym]
        expected_body_ratio = Decimal('0.5')
        expected_close_ema_diff = abs(1.5 - bot.ema9[sym])
        expected_close_ema_limit = float(CLOSE_EMA_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_close_ema_5m_ratio = abs(
            bot.last_oc_5m[sym]['close'] - bot.ema9_5m[sym]
        ) / bot.atr_values[sym]
        expected_close_ema_5m_limit = float(CLOSE_EMA_5M_FACTOR)
        expected_body_ratio_5m = abs(
            bot.last_oc_5m[sym]['close'] - bot.last_oc_5m[sym]['open']
        ) / abs(
            bot.last_oc_5m[sym]['high'] - bot.last_oc_5m[sym]['low']
        )
        closes_list = list(bot.closes_history[sym])
        atr_window_vals = list(bot.tr_history_1m[sym])[-PROGRESS_RATIO_LOOKBACK:]
        expected_progress_ratio = (
            closes_list[-1] - closes_list[-(PROGRESS_RATIO_LOOKBACK + 1)]
        ) / (sum(atr_window_vals) / len(atr_window_vals))
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertGreaterEqual(expected_volume, expected_threshold)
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
                'diff5': expected_diff5,
                'volume': expected_volume,
                'volume_threshold': expected_threshold,
                'body': expected_body,
                'body_limit': expected_body_limit,
                'body_limit_max': expected_body_limit_max,
                'body_ratio': expected_body_ratio,
                'body_ratio_5m': expected_body_ratio_5m,
                'atr1m': expected_atr1m,
                'close_ema_diff': expected_close_ema_diff,
                'close_ema_limit': expected_close_ema_limit,
                'close_ema_5m_ratio': expected_close_ema_5m_ratio,
                'close_ema_5m_limit': expected_close_ema_5m_limit,
                'pae_norm_5m': expected_pae_norm_5m,
                'progress_ratio': expected_progress_ratio,
                'progress_ratio_threshold': PROGRESS_RATIO_THRESHOLD,
                'prev_high': expected_prev_high,
                'prev_low': expected_prev_low,
            },
        )
        self.assertNotIn('pae_norm_1m', kwargs)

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

    def test_body5_counter_increments_when_ratio_above_limit(self):
        bot, sym = self._setup_bot()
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
        self.assertGreaterEqual(
            bot._last_debug[sym]['body_ratio_5m'], float(BODY_RATIO_5M_MIN)
        )
        self.assertEqual(bot.contadores['body5'], 1)
        mock_place.assert_called_once()

    def test_signal_not_sent_when_body_ratio_5m_below_limit(self):
        bot, sym = self._setup_bot()
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 1.1, "high": 1.4, "low": 0.5}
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
        self.assertLess(
            bot._last_debug[sym]['body_ratio_5m'], float(BODY_RATIO_5M_MIN)
        )
        self.assertEqual(bot.contadores['body5'], 0)
        mock_place.assert_not_called()

    def test_log_counters_includes_trend5_body5_and_close_ema(self):
        bot, sym = self._setup_bot()
        bot.contadores['trend5'] = 7
        bot.contadores['break'] = 2
        bot.contadores['body5'] = 9
        bot.contadores['close_ema'] = 3
        bot.contadores['close_ema_5m'] = 5
        bot.contadores['progress_ratio'] = 6
        bot.contadores['all_ok'] = 4
        bot.contadores['timestamp'] = 123
        with unittest.mock.patch('builtins.print') as mock_print:
            bot._log_counters(sym)
        self.assertEqual(bot.contadores['break'], 2)
        self.assertEqual(bot.contadores['timestamp'], 0)
        printed_line = mock_print.call_args_list[1][0][0]
        self.assertIn('Trend5: 7', printed_line)
        self.assertIn('Body5: 9', printed_line)
        self.assertIn('CloseEMA: 3', printed_line)
        self.assertIn('CloseEMA5m: 5', printed_line)
        self.assertIn('PR: 6', printed_line)
        self.assertIn('AllOk: 4', printed_line)
        self.assertIn('Break: 2', printed_line)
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

    def test_close_ema_5m_counter_increment(self):
        bot, sym = self._setup_bot()
        self._trigger_signal(bot, sym)
        self.assertEqual(bot.contadores['close_ema_5m'], 1)

    def test_close_ema_5m_counter_reset(self):
        bot, sym = self._setup_bot()
        self._trigger_signal(bot, sym)
        self.assertEqual(bot.contadores['close_ema_5m'], 1)
        bot.reset_counters(['close_ema_5m'])
        self.assertEqual(bot.contadores['close_ema_5m'], 0)

if __name__ == '__main__':
    unittest.main()
