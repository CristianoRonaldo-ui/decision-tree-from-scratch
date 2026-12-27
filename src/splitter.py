"""Split a dataset with a yes/no question and score the result."""

from impurity import gini


def split_dataset(features, labels, feature_index, threshold):
    """Send rows with value <= threshold left and the others right."""
    left_features, left_labels = [], []
    right_features, right_labels = [], []

    for row, label in zip(features, labels):
        if row[feature_index] <= threshold:
            left_features.append(row)
            left_labels.append(label)
        else:
            right_features.append(row)
            right_labels.append(label)

    return left_features, left_labels, right_features, right_labels


def gini_gain(parent, left, right):
    """Return how much a split reduces the Gini impurity."""
    left_weight = len(left) / len(parent)
    right_weight = len(right) / len(parent)
    return gini(parent) - left_weight * gini(left) - right_weight * gini(right)
