"""Measure how mixed a group of labels is."""

from collections import Counter


def gini(labels):
    """Return the Gini impurity: 0 means every label is the same."""
    total = len(labels)
    if total == 0:
        return 0.0

    counts = Counter(labels)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())
