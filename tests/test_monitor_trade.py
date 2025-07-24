import asyncio
import unittest
import unittest.mock
from types import SimpleNamespace, ModuleType
import sys, os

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
from imbalance import ImbalanceBot

class MonitorTradeTest(unittest.TestCase):
    def test_stop_orders_cancelled_when_trade_closes(self):
        bot = ImbalanceBot("key", "secret")
        calls = []

        async def fake_position_information(symbol):
            return [{'positionAmt': '0'}]

        async def fake_cancel_order(symbol, orderId):
            calls.append((symbol, orderId))
            return {}

        async def fake_get_order(symbol, orderId):
            return {'activateTime': 0}

        bot.client = SimpleNamespace(
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
            futures_get_order=fake_get_order,
        )

        bot.active_trades['BTCUSDT'] = {
            'direction': 'long',
            'close_side': 'SELL',
            'stop_order_id': 123,
            'trailing_order_id': 456,
            'activation_price': 100.0,
            'trailing_active': False,
        }

        with unittest.mock.patch.object(imbalance, 'TRAILING_CHECK_INTERVAL', 0):
            asyncio.run(bot._monitor_trade('BTCUSDT'))

        self.assertNotIn('BTCUSDT', bot.active_trades)
        self.assertIn(('BTCUSDT', 123), calls)
        self.assertIn(('BTCUSDT', 456), calls)

    def test_sl_cancelled_when_trailing_activates(self):
        bot = ImbalanceBot("key", "secret")
        calls = []

        async def fake_position_information(symbol):
            return [{'positionAmt': '1'}]

        async def fake_cancel_order(symbol, orderId):
            calls.append((symbol, orderId))
            return {}

        async def fake_get_order(symbol, orderId):
            return {'activateTime': 0, 'activatePrice': 99, 'status': 'NEW'}

        bot.client = SimpleNamespace(
            futures_position_information=fake_position_information,
            futures_cancel_order=fake_cancel_order,
            futures_get_order=fake_get_order,
        )

        bot.active_trades['BTCUSDT'] = {
            'direction': 'long',
            'close_side': 'SELL',
            'stop_order_id': 123,
            'trailing_order_id': 456,
            'activation_price': 100.0,
            'trailing_active': False,
        }

        async def run_and_cancel():
            task = asyncio.create_task(bot._monitor_trade('BTCUSDT'))
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        with unittest.mock.patch.object(imbalance, 'TRAILING_CHECK_INTERVAL', 0):
            asyncio.run(run_and_cancel())

        self.assertIn(('BTCUSDT', 123), calls)

if __name__ == '__main__':
    unittest.main()
