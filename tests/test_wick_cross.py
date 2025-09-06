import json
import unittest
from contextlib import ExitStack
from decimal import Decimal
from unittest.mock import patch

from collections import deque

from imbalance import (
    ImbalanceBot,
    opp_wick_ok,
    EMA_PERIOD,
    FIRST_DERIV_COUNT_1M,
    INIT_CANDLES,
    ATR_PERIOD,
    VOLUME_WINDOW,
    VOLUME_PERCENTILE,
    VOLUME_MAX_PERCENTILE,
    _calc_percentile,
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


class WickCrossTests(unittest.TestCase):
    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        import asyncio
        asyncio.run(runner())

    def test_wick_values_stored_on_1m_close(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot.symbols = [sym]
        req = EMA_PERIOD + FIRST_DERIV_COUNT_1M + 1
        bot.closes_history[sym] = deque([1.0]*req, maxlen=INIT_CANDLES)
        bot.high_history[sym] = deque([1.0]*3, maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5]*3, maxlen=INIT_CANDLES)
        bot.first_deriv_history[sym] = deque(
            [0.1]*FIRST_DERIV_COUNT_1M, maxlen=FIRST_DERIV_COUNT_1M
        )
        bot.ema9[sym] = 1.19
        bot.ema26[sym] = 1.2
        bot.ema9_5m[sym] = 1.2
        bot.ema26_5m[sym] = 1.0
        bot.ema9_5m_hist[sym] = deque([1.0, 1.2], maxlen=2)
        bot.ema9_5m_d1_hist[sym] = deque([0.2, 0.2], maxlen=2)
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

        msg = json.dumps({
            'stream': sym.lower() + '@kline_1m',
            'data': {'k': {'o': '1', 'c': '2', 'h': '3', 'l': '0.5', 'v': '1', 'x': True}}
        })
        ws = DummyWS(msg)

        patches = ExitStack()
        patches.enter_context(patch.object(bot, '_debug_state', lambda *a, **k: None))
        patches.enter_context(patch.object(bot, '_log_counters', lambda *a, **k: None))
        patches.enter_context(patch('asyncio.create_task', lambda c: None))

        self._run_reader(bot, ws, patches)

        _, exp_long = opp_wick_ok(1, 3, 0.5, 2, 'long')
        self.assertEqual(bot.last_wick_cross[sym]['long'], exp_long)
        self.assertEqual(bot.last_wick_cross[sym]['short'], Decimal('0'))
        expected_max = _calc_percentile(
            list(bot.volume_history[sym])[:-1], VOLUME_MAX_PERCENTILE
        )
        self.assertEqual(
            bot._last_debug[sym]['volume_threshold_max'], expected_max
        )


if __name__ == '__main__':
    unittest.main()
