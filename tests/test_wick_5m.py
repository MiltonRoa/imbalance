import asyncio
import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from imbalance import ImbalanceBot, opp_wick_ok, WICK_5M_MAX_RATIO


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


class Wick5mTests(unittest.TestCase):
    def _run_reader(self, bot, ws, patches):
        async def runner():
            with patches:
                await bot._reader(ws)
        asyncio.run(runner())

    def test_wick_values_logged_and_stored(self):
        bot = ImbalanceBot('k', 's')
        sym = 'TESTUSDT'
        bot.symbols = [sym]

        msg = json.dumps({
            'stream': sym.lower() + '@kline_5m',
            'data': {'k': {'o': '1', 'c': '2', 'h': '3', 'l': '0.5', 'x': True}},
        })
        ws = DummyWS(msg)

        patches = ExitStack()
        patches.enter_context(patch.object(bot, '_debug_state', lambda *a, **k: None))
        patches.enter_context(patch.object(bot, '_log_counters', lambda *a, **k: None))
        mock_print = patches.enter_context(patch('builtins.print'))

        self._run_reader(bot, ws, patches)

        _, exp_long = opp_wick_ok(1, 3, 0.5, 2, 'long')
        _, exp_short = opp_wick_ok(1, 3, 0.5, 2, 'short')

        self.assertEqual(bot.last_wick_5m[sym]['long'], exp_long)
        self.assertEqual(bot.last_wick_5m[sym]['short'], exp_short)

        printed = ' '.join(
            ' '.join(map(str, call.args)) for call in mock_print.call_args_list
        )
        self.assertIn('[DEBUG_wick5]', printed)
        self.assertIn('open:', printed)
        self.assertIn('close:', printed)
        self.assertIn('open: 1', printed)
        self.assertIn('close: 2', printed)
        self.assertIn(f"{exp_long:.6f}", printed)
        self.assertIn(f"{exp_short:.6f}", printed)
        self.assertIn(f"{float(WICK_5M_MAX_RATIO):.6f}", printed)


if __name__ == '__main__':
    unittest.main()

