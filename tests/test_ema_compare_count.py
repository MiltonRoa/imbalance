import asyncio
import json
import os
import sys
import unittest
import unittest.mock
from collections import deque
from contextlib import ExitStack
from decimal import Decimal
from types import ModuleType, SimpleNamespace


# Stub external dependencies
sys.modules.setdefault("aiohttp", ModuleType("aiohttp"))
sys.modules.setdefault("websockets", ModuleType("websockets"))
binance_stub = ModuleType("binance")
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault("binance", binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from imbalance import (
    ImbalanceBot,
    EMA_PERIOD,
    INIT_CANDLES,
    FIRST_DERIV_COUNT_1M,
    ATR_PERIOD,
    EMA_TREND_COUNT_5M,
    VOLUME_WINDOW,
    VOLUME_PERCENTILE,
    VOLUME_MAX_PERCENTILE,
    _calc_percentile,
    EMA_COMPARE_COUNT,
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


class EmaCompareCountTests(unittest.TestCase):
    def _setup_bot(self, ema_values):
        bot = ImbalanceBot("k", "s")
        sym = "TESTUSDT"
        req = EMA_PERIOD + FIRST_DERIV_COUNT_1M + 1
        bot.symbols = [sym]
        bot.closes_history[sym] = deque([1.0] * req, maxlen=INIT_CANDLES)
        bot.high_history[sym] = deque([1.0] * 3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5] * 3, maxlen=INIT_CANDLES)
        bot.first_deriv_history[sym] = deque(
            [0.1] * FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M
        )
        bot.ema_history[sym] = deque(ema_values, maxlen=FIRST_DERIV_COUNT_1M + 1)
        bot.ema9[sym] = ema_values[-1]
        bot.ema26[sym] = 5.0
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 0.8
        bot.ema9_5m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque(
            [0.2, 0.2], maxlen=EMA_TREND_COUNT_5M
        )
        bot.atr_values[sym] = 0.5
        bot.atr_values_1m[sym] = 1.0
        bot.tr_history_1m[sym] = deque([1.0] * ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.tr_history_5m[sym] = deque([0.5] * ATR_PERIOD, maxlen=ATR_PERIOD)
        bot.prev_close_1m[sym] = 1.0
        bot.prev_close_5m[sym] = 1.0
        bot.volume_history[sym] = deque(
            [1.0] * 40 + [2.0] * 10, maxlen=VOLUME_WINDOW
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
        bot.client = SimpleNamespace()
        return bot, sym

    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)

        asyncio.run(runner())

    def test_ema_compare_long_direction(self):
        original = EMA_COMPARE_COUNT
        try:
            # Set count > 2
            import imbalance as imb

            imb.EMA_COMPARE_COUNT = 3

            # Passing case
            bot, sym = self._setup_bot([1.0, 1.1])
            msg = json.dumps(
                {
                    "stream": sym.lower() + "@kline_1m",
                    "data": {"k": {"o": "1.0", "c": "1.5", "h": "1.5", "l": "0.5", "v": "1.2", "x": True}},
                }
            )
            ws = DummyWS(msg)
            patches = ExitStack()
            patches.enter_context(
                unittest.mock.patch("asyncio.create_task", lambda c: None)
            )
            patches.enter_context(
                unittest.mock.patch.object(
                    bot,
                    "_debug_state",
                    lambda *a, **k: None,
                )
            )
            mock_place = unittest.mock.Mock()
            patches.enter_context(
                unittest.mock.patch(
                    "imbalance.place_futures_order_async", new=mock_place
                )
            )
            self._run_reader(bot, ws, patches)
            self.assertEqual(bot.contadores["ema_compare"], 1)
            expected_max = _calc_percentile(
                list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
            )
            self.assertEqual(
                bot._last_debug[sym]["volume_threshold_max"], expected_max
            )
            expected_max = _calc_percentile(
                list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
            )
            self.assertEqual(
                bot._last_debug[sym]["volume_threshold_max"], expected_max
            )

            # Failing case
            bot, sym = self._setup_bot([1.3, 1.2])
            msg = json.dumps(
                {
                    "stream": sym.lower() + "@kline_1m",
                    "data": {"k": {"o": "1.0", "c": "1.5", "h": "1.5", "l": "0.5", "v": "1.2", "x": True}},
                }
            )
            ws = DummyWS(msg)
            patches = ExitStack()
            patches.enter_context(
                unittest.mock.patch("asyncio.create_task", lambda c: None)
            )
            patches.enter_context(
                unittest.mock.patch.object(
                    bot,
                    "_debug_state",
                    lambda *a, **k: None,
                )
            )
            mock_place = unittest.mock.Mock()
            patches.enter_context(
                unittest.mock.patch(
                    "imbalance.place_futures_order_async", new=mock_place
                )
            )
            self._run_reader(bot, ws, patches)
            self.assertEqual(bot.contadores["ema_compare"], 0)
        finally:
            import imbalance as imb

            imb.EMA_COMPARE_COUNT = original

    def test_ema_compare_short_direction(self):
        original = EMA_COMPARE_COUNT
        try:
            import imbalance as imb

            imb.EMA_COMPARE_COUNT = 3

            # Passing case
            bot, sym = self._setup_bot([1.2, 1.1])
            msg = json.dumps(
                {
                    "stream": sym.lower() + "@kline_1m",
                    "data": {"k": {"o": "1.4", "c": "0.5", "h": "1.5", "l": "0.4", "v": "1.2", "x": True}},
                }
            )
            ws = DummyWS(msg)
            patches = ExitStack()
            patches.enter_context(
                unittest.mock.patch("asyncio.create_task", lambda c: None)
            )
            patches.enter_context(
                unittest.mock.patch.object(
                    bot,
                    "_debug_state",
                    lambda *a, **k: None,
                )
            )
            mock_place = unittest.mock.Mock()
            patches.enter_context(
                unittest.mock.patch(
                    "imbalance.place_futures_order_async", new=mock_place
                )
            )
            self._run_reader(bot, ws, patches)
            self.assertEqual(bot.contadores["ema_compare"], 1)

            # Failing case
            bot, sym = self._setup_bot([1.1, 1.2])
            msg = json.dumps(
                {
                    "stream": sym.lower() + "@kline_1m",
                    "data": {"k": {"o": "1.4", "c": "0.5", "h": "1.5", "l": "0.4", "v": "1.2", "x": True}},
                }
            )
            ws = DummyWS(msg)
            patches = ExitStack()
            patches.enter_context(
                unittest.mock.patch("asyncio.create_task", lambda c: None)
            )
            patches.enter_context(
                unittest.mock.patch.object(
                    bot,
                    "_debug_state",
                    lambda *a, **k: None,
                )
            )
            mock_place = unittest.mock.Mock()
            patches.enter_context(
                unittest.mock.patch(
                    "imbalance.place_futures_order_async", new=mock_place
                )
            )
            self._run_reader(bot, ws, patches)
            self.assertEqual(bot.contadores["ema_compare"], 0)
        finally:
            import imbalance as imb

            imb.EMA_COMPARE_COUNT = original


if __name__ == "__main__":
    unittest.main()

