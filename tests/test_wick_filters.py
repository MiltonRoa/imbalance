from imbalance import BODY_RATIO_MIN, calculate_body_ratio, wick_filter

def test_wick_filter_basic_pass():
    assert wick_filter(2, 10, 0, 8)

def test_wick_filter_basic_fail():
    assert not wick_filter(4, 10, 0, 5)

def test_wick_filter_handles_reversed_high_low():
    # Even if high < low the function should handle it correctly
    assert wick_filter(2, 0, 10, 8)

def test_wick_filter_zero_range():
    assert not wick_filter(2, 5, 5, 8)


def test_calculate_body_ratio_matches_wick_filter():
    data = (2.0, 10.0, 0.0, 8.0)
    ratio = calculate_body_ratio(data[0], data[3], data[1], data[2])
    assert wick_filter(*data) == (ratio >= float(BODY_RATIO_MIN))

