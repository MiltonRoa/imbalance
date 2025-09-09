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

    def test_tp2_ignored_when_quantity_too_small(self):
        self.client.futures_create_order = AsyncMock(side_effect=[{}, {"orderId": 1}, {"orderId": 2}])

        asyncio.run(
            place_futures_order_async(
                self.client,
                self.bot,
                self.sym,
                'long',
                entry=100000,
                sl=99000,
                tp1=101000,
                tp2=102000,
                prev_high=101500,
                prev_low=99500,
            )
        )

        self.assertEqual(self.client.futures_create_order.await_count, 3)
        tp1_call = self.client.futures_create_order.await_args_list[2]
        self.assertEqual(tp1_call.kwargs["quantity"], "0.001")
        stop_prices = [call.kwargs.get("stopPrice") for call in self.client.futures_create_order.await_args_list]
        self.assertNotIn("102000.00", stop_prices)

    def test_two_tps_respect_step_size_and_sum(self):
        self.client.futures_create_order = AsyncMock(side_effect=[{}, {"orderId": 1}, {"orderId": 2}, {"orderId": 3}])

        asyncio.run(
            place_futures_order_async(
                self.client,
                self.bot,
                self.sym,
                'long',
                entry=30000,
                sl=29000,
                tp1=31000,
                tp2=32000,
                prev_high=30500,
                prev_low=29500,
            )
        )

        self.assertEqual(self.client.futures_create_order.await_count, 4)
        market_qty = Decimal(self.client.futures_create_order.await_args_list[0].kwargs["quantity"])
        tp1_qty = Decimal(self.client.futures_create_order.await_args_list[2].kwargs["quantity"])
        tp2_qty = Decimal(self.client.futures_create_order.await_args_list[3].kwargs["quantity"])
        step_size = Decimal("0.001")
        self.assertGreaterEqual(tp1_qty, step_size)
        self.assertGreaterEqual(tp2_qty, step_size)
        self.assertEqual(tp1_qty + tp2_qty, market_qty)


if __name__ == "__main__":
    unittest.main()
