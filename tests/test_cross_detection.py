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


def test_detect_cross_long():
    cross_long, cross_short = ImbalanceBot._detect_cross(0.5, 1.5, 1.2, 1.0, 2.0)
    assert cross_long is True
    assert cross_short is False


def test_detect_cross_short():
    cross_long, cross_short = ImbalanceBot._detect_cross(0.5, 1.5, 0.8, 1.0, 0.5)
    assert cross_short is True
    assert cross_long is False
