import unittest
from types import ModuleType
import sys
import os

sys.modules.setdefault('aiohttp', ModuleType('aiohttp'))
sys.modules.setdefault('websockets', ModuleType('websockets'))
binance_stub = ModuleType('binance')
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault('binance', binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from imbalance import ImbalanceBot

class LimitEntriesTests(unittest.TestCase):
    def setUp(self):
        self.bot = ImbalanceBot('k', 's')
        self.ts = 1_000_000

    def test_allows_only_two_entries_per_timestamp(self):
        self.assertTrue(self.bot.puede_entrar('SYM1', self.ts))
        self.assertTrue(self.bot.puede_entrar('SYM2', self.ts))
        self.assertFalse(self.bot.puede_entrar('SYM3', self.ts))
        self.assertFalse(self.bot.puede_entrar('SYM4', self.ts))

    def test_rejects_duplicate_symbol_same_timestamp(self):
        self.assertTrue(self.bot.puede_entrar('SYM1', self.ts))
        # Segunda llamada con el mismo símbolo y timestamp debe ser rechazada
        self.assertFalse(self.bot.puede_entrar('SYM1', self.ts))
        # Todavía debe permitir una segunda entrada distinta
        self.assertTrue(self.bot.puede_entrar('SYM2', self.ts))
        # Y rechazar una tercera diferente
        self.assertFalse(self.bot.puede_entrar('SYM3', self.ts))

    def test_clean_old_entries_allows_new_entries(self):
        self.assertTrue(self.bot.puede_entrar('SYM1', self.ts))
        self.assertTrue(self.bot.puede_entrar('SYM2', self.ts))
        self.assertFalse(self.bot.puede_entrar('SYM3', self.ts))

        ts2 = self.ts + 180000 + 1
        self.assertTrue(self.bot.puede_entrar('SYM3', ts2))
        self.assertTrue(self.bot.puede_entrar('SYM4', ts2))
        self.assertFalse(self.bot.puede_entrar('SYM5', ts2))

if __name__ == '__main__':
    unittest.main()
