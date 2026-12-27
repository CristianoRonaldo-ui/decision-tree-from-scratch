import pytest

from impurity import gini
from splitter import find_best_split, gini_gain, split_dataset


def test_gini_is_zero_for_a_pure_group():
    assert gini([1, 1, 1]) == 0.0


def test_gini_is_half_for_an_even_mix():
    assert gini([0, 1, 0, 1]) == 0.5


def test_gini_of_an_empty_group_is_zero():
    assert gini([]) == 0.0


def test_split_sends_values_equal_to_threshold_left():
    left_x, left_y, right_x, right_y = split_dataset([[1], [2], [3]], [0, 0, 1], 0, 2)
    assert (left_x, left_y) == ([[1], [2]], [0, 0])
    assert (right_x, right_y) == ([[3]], [1])


def test_gini_gain_matches_hand_calculation():
    left = [0, 0, 0, 0, 1]
    right = [0, 1, 1, 1, 1]
    assert gini_gain(left + right, left, right) == pytest.approx(0.18)


def test_best_split_ignores_the_useless_feature():
    features = [[5, 1], [5, 2], [5, 8], [5, 9]]
    assert find_best_split(features, [0, 0, 1, 1]) == (1, 5.0, 0.5)


def test_best_split_is_none_for_a_pure_group():
    assert find_best_split([[1], [2]], [0, 0]) is None
