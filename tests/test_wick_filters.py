from imbalance import wick_filter

def test_wick_filter_basic_pass():
    assert wick_filter(2, 10, 0, 8)

def test_wick_filter_basic_fail():
    assert not wick_filter(4, 10, 0, 5)

def test_wick_filter_handles_reversed_high_low():
    # Even if high < low the function should handle it correctly
    assert wick_filter(2, 0, 10, 8)

def test_wick_filter_zero_range():
    assert not wick_filter(2, 5, 5, 8)

