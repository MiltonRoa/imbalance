import unittest
import unittest.mock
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
    ATR_PERIOD,
    TR_HISTORY_1M_MAXLEN,
    LONG_TP_ATR_MULT,
    LONG_SL_ATR_MULT,
    SHORT_TP_ATR_MULT,
    SHORT_SL_ATR_MULT,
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
        req = EMA_PERIOD
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0] * req, maxlen=INIT_CANDLES)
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
        tr_window = TR_HISTORY_1M_MAXLEN
        bot.tr_history_1m[sym] = deque([1.0] * tr_window, maxlen=tr_window)
        bot.tr_history_5m[sym] = deque([0.5] * ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.last_oc_5m[sym] = {"open": 1.0, "close": 2.0, "high": 1.1, "low": 0.6}
        bot.client = SimpleNamespace()
        return bot, sym

    def _build_signal(self, sym, entry_price=1.5, atr=0.5, side='LONG'):
        if side == 'LONG':
            tp_price = entry_price + LONG_TP_ATR_MULT * atr
            sl_price = entry_price - LONG_SL_ATR_MULT * atr
            p_long, p_short = 0.8, 0.2
        else:
            tp_price = entry_price - SHORT_TP_ATR_MULT * atr
            sl_price = entry_price + SHORT_SL_ATR_MULT * atr
            p_long, p_short = 0.2, 0.8
        return {
            'symbol': sym,
            'side': side,
            'entry_price': entry_price,
            'tp_price': tp_price,
            'sl_price': sl_price,
            'entry_time': '2023-01-01T00:00:00',
            'p_long': p_long,
            'p_short': p_short,
            'atr5m': atr,
        }

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def _make_message(self, sym, o='1.0', c='1.5', h='1.5', l='0.5'):
        return json.dumps(
            {
                'stream': sym.lower() + '@kline_1m',
                'data': {'k': {'o': o, 'c': c, 'h': h, 'l': l, 'v': '1.2', 'x': True}},
            }
        )

    def test_no_order_when_body_flat(self):
        bot, sym = self._setup_bot()
        bot.ema9[sym] = 1.21
        msg = self._make_message(sym, o='1.3', c='1.3', h='1.5', l='1.3')
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                '_debug_state',
                lambda *a, **k: None,
            )
        )
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                'get_ml_signal_for_latest_bar',
                new=unittest.mock.Mock(return_value=None),
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_not_called()

    def test_signal_not_blocked_by_5m_alignment(self):
        bot, sym = self._setup_bot()
        bot.ema9_5m[sym] = 0.7
        bot.ema26_5m[sym] = 0.9
        msg = self._make_message(sym)
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state', lambda *a, **k: None))
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                'get_ml_signal_for_latest_bar',
                new=unittest.mock.Mock(return_value=self._build_signal(sym)),
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        mock_place.assert_called_once()

    def test_order_parameters_when_filters_pass(self):
        bot, sym = self._setup_bot()
        msg = self._make_message(sym)
        ws = DummyWS(msg)
        patches = ExitStack()
        patches.enter_context(unittest.mock.patch('asyncio.create_task', lambda c: None))
        patches.enter_context(unittest.mock.patch.object(bot, '_debug_state', lambda *a, **k: None))
        signal = self._build_signal(sym)
        patches.enter_context(
            unittest.mock.patch.object(
                bot,
                'get_ml_signal_for_latest_bar',
                new=unittest.mock.Mock(return_value=signal),
            )
        )
        mock_place = unittest.mock.Mock()
        patches.enter_context(unittest.mock.patch('imbalance.place_futures_order_async', new=mock_place))
        self._run_reader(bot, ws, patches)
        atr = signal['atr5m']
        close_price = signal['entry_price']
        expected_sl = signal['sl_price']
        expected_tp = signal['tp_price']
        args, kwargs = mock_place.call_args
        self.assertEqual(
            args[:7],
            (
                bot.client,
                bot,
                sym,
                'long',
                close_price,
                expected_sl,
                expected_tp,
            ),
        )
        self.assertEqual(args[6], expected_tp)
        self.assertEqual(kwargs, {'atr1m': bot.atr_values_1m[sym]})


if __name__ == '__main__':
    unittest.main()
