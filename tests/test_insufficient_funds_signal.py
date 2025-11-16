import asyncio
import unittest
from types import SimpleNamespace, ModuleType
from unittest.mock import AsyncMock, patch
import sys
import os

# Stub third-party modules before importing imbalance
sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))

binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.Client = SimpleNamespace(SIDE_BUY='BUY', SIDE_SELL='SELL')

class DummyBinanceException(Exception):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code

binance_stub.BinanceAPIException = DummyBinanceException
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import imbalance


class InsufficientFundsSignalTests(unittest.TestCase):
    def setUp(self):
        self.bot = imbalance.ImbalanceBot('k', 's')
        self.sym = 'TESTUSDT'
        self.bot.symbol_filters = {
            self.sym: {
                'step_size': 0.001,
                'min_qty': 0.001,
                'precision_qty': 3,
                'tick_size': 0.01,
                'precision_price': 2,
                'min_notional': 0,
            }
        }
        self.bot.atr_values[self.sym] = 0.5
        self.client = SimpleNamespace()
        self.client.futures_change_margin_type = AsyncMock(return_value=None)
        self.client.futures_change_leverage = AsyncMock(return_value=None)
        self.client.futures_leverage_bracket = AsyncMock(
            return_value=[[{'brackets': [{'initialLeverage': imbalance.LEVERAGE}]}]]
        )
        self.insufficient_exc = DummyBinanceException('Margin is insufficient.', -2019)
        self.client.futures_create_order = AsyncMock(side_effect=self.insufficient_exc)

    def test_signal_sent_even_without_funds(self):
        with patch('imbalance._send_telegram_message', new=AsyncMock()) as mock_msg, \
             patch('imbalance.asyncio.sleep', new=AsyncMock()):
            result = asyncio.run(
                imbalance.place_futures_order_async(
                    self.client,
                    self.bot,
                    self.sym,
                    'long',
                    entry=100.0,
                    sl=99.0,
                    tp1=101.0,
                )
            )

        self.assertFalse(result)
        # First call for the signal itself, second for the insufficient funds notice
        self.assertGreaterEqual(mock_msg.await_count, 2)
        calls = [c.args[0] for c in mock_msg.await_args_list]
        self.assertTrue(any('fondos insuficientes' in text.lower() for text in calls))


if __name__ == '__main__':
    unittest.main()
