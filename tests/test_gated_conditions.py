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
    FIRST_DERIV_COUNT_1M,
    ATR_PERIOD,
    EMA_TREND_COUNT_5M,
    BODY_LIMIT_ATR_FACTOR,
    BODY_LIMIT_ATR_FACTOR_MAX,
    BODY_RATIO_MIN,
    WICK_5M_MAX_RATIO,
    DIFF_FACTOR_MAX,
    MIN_VOLUME_HISTORY,
    CLOSE_EMA_ATR_FACTOR,
    VOLUME_WINDOW,
    VOLUME_PERCENTILE,
    VOLUME_MAX_PERCENTILE,
    _calc_percentile,
    place_futures_order_async,
    EMA_COMPARE_COUNT,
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
        req = EMA_PERIOD + FIRST_DERIV_COUNT_1M + 1
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0]*req, maxlen=INIT_CANDLES)
        bot.high_history[sym] = deque([1.0]*3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5]*3, maxlen=INIT_CANDLES)
        bot.first_deriv_history[sym] = deque([0.1]*FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M)
        bot.ema9[sym] = 1.19
        bot.ema26[sym] = 5.0
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 0.8
        bot.ema9_5m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [0.2, 0.2], maxlen=EMA_TREND_COUNT_5M
        )
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        bot.tr_history_1m[sym] = deque([1.0]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.tr_history_5m[sym] = deque([0.5]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.volume_history[sym] = deque(
            [1.0]*40 + [2.0]*10, maxlen=VOLUME_WINDOW
        )
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
        bot.volume_max_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_MAX_PERCENTILE
        )
        bot.last_volume[sym] = 1.2
        bot.last_wick_5m[sym] = {"long": Decimal("0"), "short": Decimal("0")}
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 2.0}
        bot.ema_history[sym] = deque(
            [bot.ema9[sym]], maxlen=FIRST_DERIV_COUNT_1M + 1
        )
        bot.client = SimpleNamespace()
        return bot, sym

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def test_counters_skip_without_cross(self):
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
        self.assertEqual(c['cross'], 0)
        self.assertEqual(c['diff'], 0)
        self.assertEqual(c['strong'], 0)
        self.assertEqual(c['volume'], 0)
        self.assertEqual(c['trend5'], 0)
        self.assertEqual(c['wick5'], 0)
        self.assertEqual(c['close_ema'], 0)
        self.assertEqual(c['all_ok'], 0)

    def test_counters_increment_with_cross(self):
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
        self.assertEqual(c['cross'], 1)
        self.assertEqual(c['diff'], 1)
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['volume'], 1)
        self.assertEqual(c['trend5'], 1)
        self.assertEqual(c['wick5'], 1)
        self.assertEqual(c['close_ema'], 1)
        self.assertEqual(c['all_ok'], 1)
        self.assertEqual(c['ema_compare'], 1)
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        atr = bot.atr_values[sym]
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        if expected_trend_strength >= 0.8:
            expected_sl = 1.5 - atr * 1.2
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = 1.5 + atr * 1.4
        else:
            expected_sl = 1.5 - atr * 1.0
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = None
        expected_pae_norm_5m = ImbalanceBot._calc_ema9_slope_5m(
            bot.ema9_5m_d1_hist[sym], bot.atr_values[sym]
        )
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_max_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
        )
        expected_body = 1.5 - 1.0
        expected_volume = bot.last_volume[sym]
        expected_body_limit = float(BODY_LIMIT_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_body_limit_max = (
            float(BODY_LIMIT_ATR_FACTOR_MAX) * bot.atr_values_1m[sym]
        )
        expected_atr1m = bot.atr_values_1m[sym]
        expected_body_ratio = Decimal('0.5')
        expected_opp_wick_ratio = Decimal('0')
        expected_wick5_ratio = bot.last_wick_5m[sym]['long']
        expected_close_ema_diff = abs(1.5 - bot.ema9[sym])
        expected_close_ema_limit = float(CLOSE_EMA_ATR_FACTOR) * bot.atr_values_1m[sym]
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold_max'], expected_max_threshold
        )
        self.assertGreaterEqual(expected_volume, expected_threshold)
        self.assertLessEqual(expected_volume, expected_max_threshold)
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
        emas_expected = list(
            reversed(list(bot.ema_history[sym])[-EMA_COMPARE_COUNT:])
        )
        self.assertEqual(
            kwargs['emas'],
            emas_expected,
        )
        self.assertEqual(
            kwargs,
            {
                'trend_strength': expected_trend_strength,
                'diff5': expected_diff5,
                'volume': expected_volume,
                'volume_threshold': expected_threshold,
                'volume_threshold_max': expected_max_threshold,
                'body': expected_body,
                'body_limit': expected_body_limit,
                'body_limit_max': expected_body_limit_max,
                'body_ratio': expected_body_ratio,
                'opp_wick_ratio': expected_opp_wick_ratio,
                'wick5_ratio': expected_wick5_ratio,
                'wick5_limit': WICK_5M_MAX_RATIO,
                'atr1m': expected_atr1m,
                'close_ema_diff': expected_close_ema_diff,
                'close_ema_limit': expected_close_ema_limit,
                'pae_norm_5m': expected_pae_norm_5m,
                'open_5m': bot.last_oc_5m[sym]['open'],
                'close_5m': bot.last_oc_5m[sym]['close'],
                'emas': emas_expected,
            },
        )

    def test_long_blocked_when_ema_decreases(self):
        bot, sym = self._setup_bot()
        bot.ema_history[sym] = deque([1.3], maxlen=FIRST_DERIV_COUNT_1M + 1)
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
        self.assertEqual(bot.contadores['cross'], 1)
        self.assertEqual(bot.contadores['ema_compare'], 0)

    def test_short_blocked_when_ema_increases(self):
        bot, sym = self._setup_bot()
        bot.ema_history[sym] = deque([1.0], maxlen=FIRST_DERIV_COUNT_1M + 1)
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
        self.assertEqual(bot.contadores['cross'], 1)
        self.assertEqual(bot.contadores['ema_compare'], 0)

    def test_diff_exceeds_upper_limit_blocks_entry(self):
        bot, sym = self._setup_bot()
        atr5 = bot.atr_values[sym]
        diff_exceeds = atr5 * float(DIFF_FACTOR_MAX) + 0.1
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
        mock_place.assert_not_called()
        self.assertEqual(bot.contadores['diff'], 0)

    def test_volume_filter_skipped_without_history(self):
        bot, sym = self._setup_bot()
        bot.volume_history[sym] = deque(
            [1.0] * (MIN_VOLUME_HISTORY - 2), maxlen=VOLUME_WINDOW
        )
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
        bot.volume_max_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_MAX_PERCENTILE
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
        expected_max_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
        )
        expected_volume = bot.last_volume[sym]
        c = bot.contadores
        self.assertEqual(c['volume'], 1)
        self.assertFalse(bot._last_debug[sym]['volume_filter_applied'])
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold_max'], expected_max_threshold
        )
        self.assertGreater(expected_volume, expected_threshold)
        mock_place.assert_called_once()

    def test_volume_filter_blocks_when_below_limit(self):
        bot, sym = self._setup_bot()
        bot.volume_history[sym] = deque([2.0] * VOLUME_WINDOW, maxlen=VOLUME_WINDOW)
        bot.volume_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_PERCENTILE
        )
        bot.volume_max_threshold[sym] = _calc_percentile(
            bot.volume_history[sym], VOLUME_MAX_PERCENTILE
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
        expected_max_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
        )
        expected_volume = bot.last_volume[sym]
        c = bot.contadores
        self.assertEqual(c['volume'], 0)
        self.assertTrue(bot._last_debug[sym]['volume_filter_applied'])
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold_max'], expected_max_threshold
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
        mock_place.assert_not_called()

    def test_long_allows_on_uptrend(self):
        bot, sym = self._setup_bot()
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
        self.assertEqual(bot.contadores['ema_compare'], 1)
        expected_diff5 = abs(bot.ema9_5m[sym] - bot.ema26_5m[sym])
        atr = bot.atr_values[sym]
        expected_trend_strength = expected_diff5 / atr if atr else 0.0
        if expected_trend_strength >= 0.8:
            expected_sl = 1.5 - atr * 1.2
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = 1.5 + atr * 1.4
        else:
            expected_sl = 1.5 - atr * 1.0
            expected_tp1 = 1.5 + atr * 1.0
            expected_tp2 = None
        expected_pae_norm_5m = ImbalanceBot._calc_ema9_slope_5m(
            bot.ema9_5m_d1_hist[sym], bot.atr_values[sym]
        )
        expected_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_PERCENTILE
        )
        expected_max_threshold = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
        )
        expected_body = 1.5 - 1.0
        expected_volume = bot.last_volume[sym]
        expected_body_limit = float(BODY_LIMIT_ATR_FACTOR) * bot.atr_values_1m[sym]
        expected_body_limit_max = (
            float(BODY_LIMIT_ATR_FACTOR_MAX) * bot.atr_values_1m[sym]
        )
        expected_atr1m = bot.atr_values_1m[sym]
        expected_body_ratio = Decimal('0.5')
        expected_opp_wick_ratio = Decimal('0')
        expected_wick5_ratio = bot.last_wick_5m[sym]['long']
        expected_close_ema_diff = abs(1.5 - bot.ema9[sym])
        expected_close_ema_limit = float(CLOSE_EMA_ATR_FACTOR) * bot.atr_values_1m[sym]
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold'], expected_threshold
        )
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold_max'], expected_max_threshold
        )
        self.assertGreaterEqual(expected_volume, expected_threshold)
        self.assertLessEqual(expected_volume, expected_max_threshold)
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
        emas_expected = list(
            reversed(list(bot.ema_history[sym])[-EMA_COMPARE_COUNT:])
        )
        self.assertEqual(
            kwargs['emas'],
            emas_expected,
        )
        self.assertEqual(
            kwargs,
            {
                'trend_strength': expected_trend_strength,
                'diff5': expected_diff5,
                'volume': expected_volume,
                'volume_threshold': expected_threshold,
                'volume_threshold_max': expected_max_threshold,
                'body': expected_body,
                'body_limit': expected_body_limit,
                'body_limit_max': expected_body_limit_max,
                'body_ratio': expected_body_ratio,
                'opp_wick_ratio': expected_opp_wick_ratio,
                'wick5_ratio': expected_wick5_ratio,
                'wick5_limit': WICK_5M_MAX_RATIO,
                'atr1m': expected_atr1m,
                'close_ema_diff': expected_close_ema_diff,
                'close_ema_limit': expected_close_ema_limit,
                'pae_norm_5m': expected_pae_norm_5m,
                'open_5m': bot.last_oc_5m[sym]['open'],
                'close_5m': bot.last_oc_5m[sym]['close'],
                'emas': emas_expected,
            },
        )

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

    def test_long_fails_when_wick5_ratio_above_max(self):
        bot, sym = self._setup_bot()
        bot.last_wick_5m[sym]['long'] = WICK_5M_MAX_RATIO + Decimal('0.01')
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
        self.assertEqual(bot.contadores['wick5'], 0)
        self.assertEqual(bot._last_debug[sym]['wick5_ratio'], bot.last_wick_5m[sym]['long'])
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

    def test_long_fails_when_opp_wick_ratio_above_max(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.6', 'h': '2.0', 'l': '0.9', 'v': '1.2', 'x': True}}})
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

    def test_log_counters_includes_trend5_and_close_ema(self):
        bot, sym = self._setup_bot()
        bot.contadores['trend5'] = 7
        bot.contadores['cross'] = 2
        bot.contadores['close_ema'] = 3
        bot.contadores['all_ok'] = 4
        bot.contadores['candle5_dir'] = 5
        bot.contadores['timestamp'] = 123
        with unittest.mock.patch('builtins.print') as mock_print:
            bot._log_counters(sym)
        self.assertEqual(bot.contadores['cross'], 2)
        self.assertEqual(bot.contadores['timestamp'], 0)
        # ``candle5_dir`` ya no se reinicia, se conserva el valor previo
        # hasta que el bot se refiltre o se reinicie por completo.
        self.assertEqual(bot.contadores['candle5_dir'], 5)
        printed_line = mock_print.call_args_list[1][0][0]
        self.assertIn('Trend5: 7', printed_line)
        self.assertIn('CloseEMA: 3', printed_line)
        self.assertIn('AllOk: 4', printed_line)
        self.assertIn('Cross: 2', printed_line)
        self.assertIn('Candle5Dir: 5', printed_line)

    def test_candle5_dir_counter_increments(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m',
                          'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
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
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters', lambda *a, **k: None))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['candle5_dir'], 1)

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

    def test_place_futures_order_async_includes_emas(self):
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

        client = unittest.mock.AsyncMock()
        client.futures_change_margin_type.return_value = None
        client.futures_change_leverage.return_value = None
        client.futures_create_order = unittest.mock.AsyncMock(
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

        bot.ema_history[sym] = deque([1.1, 1.2], maxlen=FIRST_DERIV_COUNT_1M + 1)

        def dummy_create_task(coro):
            coro.close()
            return None

        with unittest.mock.patch(
            'imbalance.aiohttp.ClientSession',
            return_value=mock_session,
            create=True,
        ):
            with unittest.mock.patch('asyncio.create_task', side_effect=dummy_create_task):
                with unittest.mock.patch(
                    'imbalance.Client', SimpleNamespace(SIDE_BUY='BUY', SIDE_SELL='SELL')
                ):
                    asyncio.run(
                        place_futures_order_async(
                            client,
                            bot,
                            sym,
                            'long',
                            entry=1.0,
                            sl=0.9,
                            tp1=1.2,
                            emas=list(
                                reversed(list(bot.ema_history[sym])[-EMA_COMPARE_COUNT:])
                            ),
                        )
                    )

        sent_text = mock_session.data["text"]
        emas_expected = "/".join(
            f"{e:.6f}"
            for e in list(reversed(list(bot.ema_history[sym])[-EMA_COMPARE_COUNT:]))
        )
        self.assertIn(f"EMA1m: {emas_expected}", sent_text)

if __name__ == '__main__':
    unittest.main()
