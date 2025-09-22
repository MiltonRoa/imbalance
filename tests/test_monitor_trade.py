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
from imbalance import ImbalanceBot, INIT_CANDLES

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
            'tp_order_ids': [456, 789],
        }

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(bot._monitor_trade('BTCUSDT'))

        self.assertNotIn('BTCUSDT', bot.active_trades)
        self.assertIn(('BTCUSDT', 123), calls)
        self.assertIn(('BTCUSDT', 456), calls)
        self.assertIn(('BTCUSDT', 789), calls)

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
            'tp_order_ids': [777, 888],
        }

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(bot._monitor_trade('ETHUSDT'))

        self.assertNotIn('ETHUSDT', bot.active_trades)
        self.assertEqual(sorted(calls), [('ETHUSDT', 555), ('ETHUSDT', 777), ('ETHUSDT', 888)])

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
            'tp_order_ids': [456, 789],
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

    def test_tp1_filled_marks_trade_without_moving_stop(self):
        bot = ImbalanceBot("key", "secret")
        cancel_calls = []
        order_checks = []

        async def fake_get_order(symbol, orderId):
            order_checks.append((symbol, orderId))
            tp_event.set()
            return {'status': 'FILLED'}

        async def fake_position_information(symbol):
            return [{'positionAmt': '1'}]

        async def fake_cancel_order(symbol, orderId):
            cancel_calls.append((symbol, orderId))
            return {}

        tp_event = asyncio.Event()

        bot.client = SimpleNamespace(
            futures_get_order=fake_get_order,
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
        )

        bot.active_trades['BTCUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 321,
            'tp_order_ids': [654],
            'tp1_order_id': 111,
            'entry_price': 100.0,
            'precision_price': 2,
            'tp1_filled': False,
        }

        async def run_and_cancel():
            task = asyncio.create_task(bot._monitor_trade('BTCUSDT'))
            await asyncio.wait_for(tp_event.wait(), timeout=1)
            await asyncio.sleep(0)
            self.assertTrue(bot.active_trades['BTCUSDT']['tp1_filled'])
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with unittest.mock.patch.object(imbalance, 'ORDER_CHECK_INTERVAL', 0):
            asyncio.run(run_and_cancel())

        self.assertEqual(cancel_calls, [])
        self.assertEqual(order_checks, [('BTCUSDT', 111)])

    def test_dashboard_displays_tp_id(self):
        bot = ImbalanceBot("key", "secret")
        bot.active_trades['BTCUSDT'] = {
            'close_side': 'SELL',
            'stop_order_id': 10,
            'tp_order_ids': [20],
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
        self.assertTrue(any('TPIDs: 20' in line for line in output))


if __name__ == '__main__':
    unittest.main()
