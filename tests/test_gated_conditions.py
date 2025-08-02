import unittest
import unittest.mock
import asyncio
import json
from types import ModuleType, SimpleNamespace
import sys
import os
from collections import deque
from contextlib import ExitStack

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
    PAE_COUNT_5M,
    FIRST_DERIV_COUNT_1M,
    ATR_PERIOD,
    BODY_AVG_PERIOD,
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

class GatedConditionTests(unittest.TestCase):
    def _setup_bot(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        req = EMA_PERIOD + FIRST_DERIV_COUNT_1M + 1
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0]*req, maxlen=INIT_CANDLES)
        bot.high_history[sym] = deque([1.0]*3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5]*3, maxlen=INIT_CANDLES)
        bot.pae_history_5m[sym] = deque([0.1, 0.2], maxlen=PAE_COUNT_5M)
        bot.first_deriv_history[sym] = deque([0.1]*FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M)
        bot.ema9[sym] = 1.19
        bot.ema26[sym] = 1.2
        bot.ema9_5m[sym] = 2.0
        bot.ema26_5m[sym] = 1.0
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        bot.tr_history_1m[sym] = deque([1.0]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.tr_history_5m[sym] = deque([0.5]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.volume_history[sym] = deque([1.0]*20, maxlen=20)
        bot.last_volume[sym] = 1.2
        bot.body_history[sym] = deque([0.5, 0.5, 0.5, 0.1, 0.1], maxlen=INIT_CANDLES)
        bot.client = SimpleNamespace()
        return bot, sym

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def test_counters_skip_without_cross(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.2', 'h': '1.2', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        c = bot.contadores
        self.assertEqual(c['cross'], 0)
        self.assertEqual(c['pae1'], 0)
        self.assertEqual(c['diff'], 0)
        self.assertEqual(c['pae5m'], 0)
        self.assertEqual(c['strong'], 0)
        self.assertEqual(c['volume'], 0)
        self.assertEqual(c['ema1m'], 0)
        self.assertEqual(c['bodyratio'], 0)
        self.assertEqual(c['bodyavg'], 0)

    def test_counters_increment_with_cross(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        c = bot.contadores
        self.assertEqual(c['cross'], 1)
        self.assertEqual(c['pae1'], 1)
        self.assertEqual(c['diff'], 1)
        self.assertEqual(c['pae5m'], 1)
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['volume'], 1)
        self.assertEqual(c['ema1m'], 1)
        self.assertEqual(c['bodyratio'], 1)
        self.assertEqual(c['bodyavg'], 1)
        mock_place.assert_called_once()

    def test_long_fails_when_body_below_threshold(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.27', 'c': '1.3', 'h': '1.3', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)

    def test_long_fails_when_body_ratio_below_threshold(self):
        bot, sym = self._setup_bot()
        bot.body_history[sym] = deque([1.0]*BODY_AVG_PERIOD, maxlen=INIT_CANDLES)
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['bodyratio'], 0)
        mock_place.assert_not_called()

    def test_signal_blocked_when_prev_bodies_not_below_avg(self):
        bot, sym = self._setup_bot()
        bot.body_history[sym] = deque([1.0, 1.0, 1.0, 0.5, 1.2], maxlen=INIT_CANDLES)
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '2.0', 'h': '2.0', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['bodyavg'], 0)
        self.assertEqual(bot.contadores['bodyratio'], 1)
        mock_place.assert_not_called()

    def test_long_fails_when_body_negative(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.5', 'c': '1.3', 'h': '1.5', 'l': '0.4', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda sym, close_price=None, open_price=None, high_val=None, low_val=None, ema9_1m=None, ema26_1m=None: None,
            )
        )
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)


if __name__ == '__main__':
    unittest.main()
