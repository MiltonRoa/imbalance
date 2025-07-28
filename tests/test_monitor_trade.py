import asyncio
import unittest
import unittest.mock
from types import SimpleNamespace, ModuleType
import sys, os
from collections import deque

# Stub external dependencies to import imbalance without installing them
sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
class DummyExc(Exception):
    pass
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = DummyExc
class DummyClient:
    SIDE_BUY = 'BUY'
    SIDE_SELL = 'SELL'
binance_stub.Client = DummyClient
sys.modules.setdefault('binance', binance_stub)

# Ensure local module is imported before any installed package named 'imbalance'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import imbalance
from imbalance import ImbalanceBot, INIT_CANDLES, PAE_COUNT_1M, PAE_COUNT_5M

class MonitorTradeTest(unittest.TestCase):
    def test_orders_cancelled_when_trade_closes(self):
        bot = ImbalanceBot("key", "secret")
        calls = []

        async def fake_position_information(symbol):
            return [{'positionAmt': '0'}]

        async def fake_cancel_order(symbol, orderId):
            calls.append((symbol, orderId))
            return {}

        bot.client = SimpleNamespace(
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
        )

        bot.active_trades['BTCUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 123,
            'tp_order_id': 456,
        }

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(bot._monitor_trade('BTCUSDT'))

        self.assertNotIn('BTCUSDT', bot.active_trades)
        self.assertIn(('BTCUSDT', 123), calls)
        self.assertIn(('BTCUSDT', 456), calls)

    def test_trade_removed_after_position_closes(self):
        bot = ImbalanceBot("key", "secret")
        calls = []

        async def fake_position_information(symbol):
            return [{'positionAmt': '0'}]

        async def fake_cancel_order(symbol, orderId):
            calls.append((symbol, orderId))
            return {}

        bot.client = SimpleNamespace(
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
        )

        bot.active_trades['ETHUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 555,
            'tp_order_id': 777,
        }

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(bot._monitor_trade('ETHUSDT'))

        self.assertNotIn('ETHUSDT', bot.active_trades)
        self.assertEqual(sorted(calls), [('ETHUSDT', 555), ('ETHUSDT', 777)])

    def test_no_cancel_when_position_open(self):
        bot = ImbalanceBot("key", "secret")
        calls = []

        async def fake_position_information(symbol):
            return [{'positionAmt': '1'}]

        async def fake_cancel_order(symbol, orderId):
            calls.append((symbol, orderId))
            return {}

        bot.client = SimpleNamespace(
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
        )

        bot.active_trades['BTCUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 123,
            'tp_order_id': 456,
        }

        async def run_and_cancel():
            task = asyncio.create_task(bot._monitor_trade('BTCUSDT'))
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(run_and_cancel())

        self.assertEqual(calls, [])

    def test_dashboard_displays_tp_id(self):
        bot = ImbalanceBot("key", "secret")
        bot.active_trades['BTCUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 10,
            'tp_order_id': 20,
        }

        async def run_dashboard_once():
            with unittest.mock.patch('os.system'), \
                 unittest.mock.patch('builtins.print') as mock_print:
                task = asyncio.create_task(bot._dashboard_loop())
                await asyncio.sleep(0.05)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            return [" ".join(str(a) for a in call.args) for call in mock_print.call_args_list]

        output = asyncio.run(run_dashboard_once())
        self.assertTrue(any('TPID: 20' in line for line in output))

    def test_expansion_computed_after_start(self):
        bot = ImbalanceBot("k", "s")
        sym = 'TESTUSDT'
        bot.high_history[sym] = deque([1, 2, 3, 4], maxlen=INIT_CANDLES)
        bot.low_history[sym] = deque([0.5, 1, 1.5, 2], maxlen=INIT_CANDLES)
        bot.closes_history[sym] = deque([1, 1, 1, 1], maxlen=INIT_CANDLES)
        bot.pae_history[sym] = deque([0.1, 0.2, 0.3], maxlen=PAE_COUNT_1M)
        bot.pae_history_5m[sym] = deque(maxlen=PAE_COUNT_5M)
        bot.ema9_5m[sym] = bot.ema26_5m[sym] = 1
        bot.atr_values[sym] = 1
        bot.atr_values_1m[sym] = 1

        with unittest.mock.patch('builtins.print'):
            bot._debug_state(sym)

        self.assertIsNotNone(bot.expansion_long[sym])
        self.assertIsNotNone(bot.expansion_short[sym])
        self.assertIsNotNone(bot.last_expansion[sym])

if __name__ == '__main__':
    unittest.main()
