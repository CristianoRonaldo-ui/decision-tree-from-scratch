from tree import build_tree, format_tree, predict

FEATURES = [[1], [2], [3]]
LABELS = [0, 1, 0]


def test_depth_zero_predicts_the_majority_label():
    assert build_tree(FEATURES, LABELS, max_depth=0) == {"prediction": 0}


def test_depth_one_is_too_shallow_for_this_pattern():
    tree = build_tree(FEATURES, LABELS, max_depth=1)
    assert predict(tree, FEATURES) != LABELS


def test_depth_two_learns_the_pattern():
    tree = build_tree(FEATURES, LABELS, max_depth=2)
    assert predict(tree, FEATURES) == LABELS


def test_format_tree_prints_readable_rules():
    tree = build_tree([[1], [3]], [0, 1], max_depth=1)
    expected = "if age <= 2:\n    predict 0\nelse:\n    predict 1"
    assert format_tree(tree, ["age"]) == expected
