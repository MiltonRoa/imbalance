import pytest
from imbalance import wick_filter, opp_wick_ok, BODY_RATIO_MIN, OPP_WICK_MAX_RATIO


def test_wick_filter_basic_pass():
    assert wick_filter(2, 10, 0, 8)


def test_wick_filter_basic_fail():
    assert not wick_filter(4, 10, 0, 5)


def test_wick_filter_handles_reversed_high_low():
    # Even if high < low the function should handle it correctly
    assert wick_filter(2, 0, 10, 8)


def test_wick_filter_zero_range():
    assert not wick_filter(2, 5, 5, 8)


def test_opp_wick_ok_long_pass():
    ok, ratio = opp_wick_ok(2, 6, 1, 5, "long")
    assert ok and ratio <= OPP_WICK_MAX_RATIO


def test_opp_wick_ok_long_fail():
    ok, ratio = opp_wick_ok(2, 9, 1, 5, "long")
    assert not ok and ratio > OPP_WICK_MAX_RATIO


def test_opp_wick_ok_short_pass():
    ok, ratio = opp_wick_ok(5, 6, 1, 2, "short")
    assert ok and ratio <= OPP_WICK_MAX_RATIO


def test_opp_wick_ok_handles_reversed_high_low():
    ok, ratio = opp_wick_ok(2, 1, 6, 5, "long")
    assert ok and ratio >= 0


def test_opp_wick_ok_invalid_side():
    with pytest.raises(ValueError):
        opp_wick_ok(2, 6, 1, 5, "invalid")
