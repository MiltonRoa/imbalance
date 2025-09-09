import os
import sys
from types import ModuleType

sys.modules.setdefault("aiohttp", ModuleType("aiohttp"))
sys.modules.setdefault("websockets", ModuleType("websockets"))
binance_stub = ModuleType("binance")
binance_stub.AsyncClient = object
binance_stub.BinanceAPIException = Exception
binance_stub.Client = object
sys.modules.setdefault("binance", binance_stub)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from imbalance import ImbalanceBot


def test_detect_break_long():
    break_long, break_short = ImbalanceBot._detect_break(1.6, 1.5, 0.5)
    assert break_long is True
    assert break_short is False


def test_detect_break_short():
    break_long, break_short = ImbalanceBot._detect_break(0.4, 1.5, 0.5)
    assert break_short is True
    assert break_long is False
