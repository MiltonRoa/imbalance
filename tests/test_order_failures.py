import asyncio
import unittest
from types import SimpleNamespace, ModuleType
import sys, os
from unittest.mock import AsyncMock, patch

# Stub external modules
sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))

binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import imbalance

class DummyClient:
    SIDE_BUY = 'BUY'
    SIDE_SELL = 'SELL'

class PlaceFuturesOrderFailureTests(unittest.TestCase):
    def _run(self, fail_step):
        client = SimpleNamespace()
        market_resp = {"orderId": 1}
        sl_resp = {"orderId": 2}
        close_resp = {"orderId": 99}
        if fail_step == 'sl':
            side_effect = [market_resp, Exception('SL fail'), close_resp]
        else:
            side_effect = [market_resp, sl_resp, Exception('TP fail'), close_resp]
        client.futures_create_order = AsyncMock(side_effect=side_effect)
        client.futures_position_information = AsyncMock(
            side_effect=[[{"positionAmt": "1"}], [{"positionAmt": "0"}]]
        )
        client.futures_change_margin_type = AsyncMock(return_value={})
        client.futures_change_leverage = AsyncMock(return_value={})
        client.futures_leverage_bracket = AsyncMock(
            return_value=[[{"brackets": [{"initialLeverage": imbalance.LEVERAGE}]}]]
        )
        bot = SimpleNamespace(active_trades={})
        bot.symbol_filters = {
            'BTCUSDT': {
                'step_size': 0.001,
                'min_qty': 0.001,
                'precision_qty': 3,
                'tick_size': 0.01,
                'precision_price': 2,
                'min_notional': 0.0,
            }
        }
        with patch.object(imbalance.asyncio, 'sleep', AsyncMock()), \
             patch.object(imbalance.logger, 'error') as mock_log, \
             patch.object(imbalance, 'Client', DummyClient):
            result = asyncio.run(
                imbalance.place_futures_order_async(
                    client,
                    bot,
                    'BTCUSDT',
                    'long',
                    100.0,
                    99.0,
                    101.0,
                    prev_high=101.0,
                    prev_low=99.0,
                )
            )
        self.assertFalse(result)
        mock_log.assert_called()
        return client

    def test_close_on_sl_failure(self):
        client = self._run('sl')
        self.assertEqual(client.futures_create_order.await_count, 3)
        self.assertGreaterEqual(client.futures_position_information.await_count, 1)

    def test_close_on_tp_failure(self):
        client = self._run('tp')
        self.assertEqual(client.futures_create_order.await_count, 4)
        self.assertGreaterEqual(client.futures_position_information.await_count, 1)

if __name__ == '__main__':
    unittest.main()
