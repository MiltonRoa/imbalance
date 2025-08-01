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
    PAE_COUNT_1M,
    PAE_COUNT_5M,
    FIRST_DERIV_COUNT_1M,
    ATR_PERIOD,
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
        req = EMA_PERIOD + PAE_COUNT_1M + 2
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0]*req, maxlen=INIT_CANDLES)
        bot.high_history[sym] = deque([1.0]*3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5]*3, maxlen=INIT_CANDLES)
        bot.pae_history[sym] = deque([0.1]*PAE_COUNT_1M, maxlen=PAE_COUNT_1M)
        bot.pae_history_5m[sym] = deque([0.1, 0.2], maxlen=PAE_COUNT_5M)
        bot.first_deriv_history[sym] = deque([0.1]*FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M)
        bot.ema9_5m[sym] = 2.0
        bot.ema26_5m[sym] = 1.0
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        bot.tr_history_1m[sym] = deque([1.0]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.tr_history_5m[sym] = deque([0.5]*ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.asymmetry[sym] = 1.0
        bot.volume_history[sym] = deque([1.0]*20, maxlen=20)
        bot.last_volume[sym] = 1.2
        bot.client = SimpleNamespace()
        return bot, sym

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def test_counters_skip_when_fd_fails(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(False, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_passes_structure_filter', return_value=(True, None, None, 0)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        c = bot.contadores
        self.assertEqual(c['pae1'], 0)
        self.assertEqual(c['pae'], 0)
        self.assertEqual(c['diff'], 0)
        self.assertEqual(c['pae5m'], 0)
        self.assertEqual(c['strong'], 0)
        self.assertEqual(c['volume'], 0)
        self.assertEqual(c['structure'], 0)

    def test_counters_increment_when_fd_passes(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_passes_structure_filter', return_value=(True, None, None, 0)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        c = bot.contadores
        self.assertEqual(c['pae1'], 1)
        self.assertEqual(c['pae'], 1)
        self.assertEqual(c['diff'], 1)
        self.assertEqual(c['pae5m'], 1)
        self.assertEqual(c['strong'], 1)
        self.assertEqual(c['volume'], 1)
        self.assertEqual(c['structure'], 1)

    def test_long_fails_when_body_below_threshold(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.3', 'h': '1.3', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)

    def test_long_fails_when_body_negative(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '0.5', 'h': '1.1', 'l': '0.4', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['strong'], 0)

    def test_structure_counter_increment_when_passes(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_passes_structure_filter', return_value=(True, None, None, 0)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['structure'], 1)

    def test_structure_counter_not_increment_when_fails(self):
        bot, sym = self._setup_bot()
        msg = json.dumps({'stream': sym.lower()+'@kline_1m', 'data': {'k': {'o': '1.0', 'c': '1.5', 'h': '1.5', 'l': '0.5', 'v': '1.2', 'x': True}}})
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_first_deriv', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_should_trigger_signal', return_value=(True, False)))
        patches.enter_context(unittest.mock.patch.object(bot, '_passes_structure_filter', return_value=(False, None, None, 0)))
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state'))
        patches.enter_context(unittest.mock.patch.object(bot, '_log_counters'))
        def noop(*a, **k):
            pass
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=noop))
        self._run_reader(bot, ws, patches)
        self.assertEqual(bot.contadores['structure'], 0)

    def test_structure_filter_rejects_when_recorrido_exceeds_70pct(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot.high_history[sym] = deque([], maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([], maxlen=INIT_CANDLES)
        with unittest.mock.patch.object(bot, '_last_swings', return_value=(100, 80)):
            passed, sh, sl, rec = bot._passes_structure_filter(sym, 97, True, False)
        self.assertFalse(passed)
        self.assertEqual(rec, 17)

if __name__ == '__main__':
    unittest.main()
