import asyncio
import unittest
from types import ModuleType
import sys
import os

# Stub external dependencies to import imbalance without installing them
sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

# Ensure local module is imported before any installed package named 'imbalance'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import ImbalanceBot


class SymbolFilterPrecisionTests(unittest.TestCase):
    def test_precisions_non_power_of_ten(self):
        bot = ImbalanceBot('k', 's')

        class FakeClient:
            async def futures_exchange_info(self):
                return {
                    "symbols": [
                        {
                            "symbol": "TESTAUSDT",
                            "filters": [
                                {"filterType": "LOT_SIZE", "stepSize": "0.05", "minQty": "0.05"},
                                {"filterType": "PRICE_FILTER", "tickSize": "0.05"},
                            ],
                        },
                        {
                            "symbol": "TESTBUSDT",
                            "filters": [
                                {"filterType": "LOT_SIZE", "stepSize": "0.005", "minQty": "0.005"},
                                {"filterType": "PRICE_FILTER", "tickSize": "0.005"},
                            ],
                        },
                    ]
                }

        async def run():
            bot.client = FakeClient()
            await bot._cache_symbol_filters()

        asyncio.run(run())

        self.assertEqual(bot.symbol_filters["TESTAUSDT"]["precision_qty"], 2)
        self.assertEqual(bot.symbol_filters["TESTAUSDT"]["precision_price"], 2)
        self.assertEqual(bot.symbol_filters["TESTBUSDT"]["precision_qty"], 3)
        self.assertEqual(bot.symbol_filters["TESTBUSDT"]["precision_price"], 3)


if __name__ == "__main__":
    unittest.main()
