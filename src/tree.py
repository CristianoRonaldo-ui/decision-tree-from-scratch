"""Build a decision tree with recursion."""

from collections import Counter

from splitter import find_best_split, split_dataset


def majority_label(labels):
    """Return the most common label."""
    return Counter(labels).most_common(1)[0][0]


def build_tree(features, labels, max_depth, depth=0):
    """Return a nested dict of question nodes and leaves."""
    split = None
    if depth < max_depth:
        split = find_best_split(features, labels)
    if split is None:
        return {"prediction": majority_label(labels)}

    feature_index, threshold, _ = split
    left_features, left_labels, right_features, right_labels = split_dataset(
        features, labels, feature_index, threshold
    )
    return {
        "feature_index": feature_index,
        "threshold": threshold,
        "left": build_tree(left_features, left_labels, max_depth, depth + 1),
        "right": build_tree(right_features, right_labels, max_depth, depth + 1),
    }
