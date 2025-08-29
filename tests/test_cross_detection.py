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
    curr_dir, cross_long, cross_short = ImbalanceBot._detect_cross(
        "below", 0, 0, 2, 1
    )
    assert curr_dir == "above"
    assert cross_long is True
    assert cross_short is False

def test_detect_cross_short():
    curr_dir, cross_long, cross_short = ImbalanceBot._detect_cross(
        "above", 0, 0, 1, 2
    )
    assert curr_dir == "below"
    assert cross_short is True
    assert cross_long is False

def test_detect_cross_equal_to_long():
    curr_dir, cross_long, cross_short = ImbalanceBot._detect_cross(
        None, 1, 1, 2, 1
    )
    assert curr_dir == "above"
    assert cross_long is True
    assert cross_short is False


def test_detect_cross_equal_to_short():
    curr_dir, cross_long, cross_short = ImbalanceBot._detect_cross(
        None, 1, 1, 1, 2
    )
    assert curr_dir == "below"
    assert cross_short is True
    assert cross_long is False
