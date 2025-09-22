import asyncio
import unittest
from types import SimpleNamespace
from decimal import Decimal
from unittest.mock import AsyncMock, patch

from imbalance import ImbalanceBot, place_futures_order_async


class TPQuantitySplitTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')
        self.sym = 'TESTUSDT'
        self.bot.symbol_filters = {
            self.sym: {
                "step_size": 0.001,
                "min_qty": 0.001,
                "precision_qty": 3,
                "tick_size": 0.01,
                "precision_price": 2,
                "min_notional": 0,
            }
        }

        self.client = AsyncMock()
        self.client.futures_change_margin_type.return_value = None
        self.client.futures_change_leverage.return_value = None

        class MockResponse:
            status = 200

            async def text(self):
                return ""

        class MockSession:
            def __init__(self):
                self.data = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                pass

            async def post(self, url, data):
                self.data = data
                return MockResponse()

        self.mock_session = MockSession()

        def dummy_create_task(coro):
            coro.close()
            return None

        self.patcher_session = patch('imbalance.aiohttp.ClientSession', return_value=self.mock_session, create=True)
        self.patcher_task = patch('asyncio.create_task', side_effect=dummy_create_task)
        self.patcher_client = patch('imbalance.Client', SimpleNamespace(SIDE_BUY='BUY', SIDE_SELL='SELL'))

        self.patcher_session.start()
        self.patcher_task.start()
        self.patcher_client.start()

    def tearDown(self):
        self.patcher_session.stop()
        self.patcher_task.stop()
        self.patcher_client.stop()

    def test_tp_uses_full_quantity(self):
        self.client.futures_create_order = AsyncMock(side_effect=[{}, {"orderId": 1}, {"orderId": 2}])

        asyncio.run(
            place_futures_order_async(
                self.client,
                self.bot,
                self.sym,
                'long',
                entry=20000,
                sl=19000,
                tp1=21000,
            )
        )

        self.assertEqual(self.client.futures_create_order.await_count, 3)
        market_call = self.client.futures_create_order.await_args_list[0]
        market_qty = Decimal(market_call.kwargs["quantity"])
        tp_calls = [
            call
            for call in self.client.futures_create_order.await_args_list
            if call.kwargs.get("type") == "TAKE_PROFIT_MARKET"
        ]
        self.assertEqual(len(tp_calls), 1)
        tp_qty = Decimal(tp_calls[0].kwargs["quantity"])
        self.assertEqual(tp_qty, market_qty)

    def test_tp_stop_price_matches_expected(self):
        self.client.futures_create_order = AsyncMock(side_effect=[{}, {"orderId": 1}, {"orderId": 2}])

        asyncio.run(
            place_futures_order_async(
                self.client,
                self.bot,
                self.sym,
                'long',
                entry=100000,
                sl=99000,
                tp1=101500,
            )
        )

        tp_calls = [
            call
            for call in self.client.futures_create_order.await_args_list
            if call.kwargs.get("type") == "TAKE_PROFIT_MARKET"
        ]
        self.assertEqual(len(tp_calls), 1)
        self.assertEqual(tp_calls[0].kwargs["stopPrice"], "101500.00")
        self.assertNotIn("quantity", self.client.futures_create_order.await_args_list[1].kwargs)


if __name__ == "__main__":
    unittest.main()
