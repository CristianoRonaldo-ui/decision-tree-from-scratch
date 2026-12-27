"""Evaluate a decision tree with k-fold cross-validation."""

import random

from metrics import classification_report
from tree import build_tree, predict


def stratified_k_fold(labels, k=5, seed=42):
    """Return k lists of row indices with similar class ratios."""
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]

    for label in sorted(set(labels)):
        indices = [i for i, y in enumerate(labels) if y == label]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % k].append(index)

    return folds


def cross_validate(features, labels, max_depth, k=5):
    """Return one classification report per fold."""
    reports = []

    for fold in stratified_k_fold(labels, k):
        held_out = set(fold)
        train_indices = [i for i in range(len(labels)) if i not in held_out]

        x_train = [features[i] for i in train_indices]
        y_train = [labels[i] for i in train_indices]
        x_valid = [features[i] for i in fold]
        y_valid = [labels[i] for i in fold]

        tree = build_tree(x_train, y_train, max_depth)
        reports.append(classification_report(y_valid, predict(tree, x_valid)))

    return reports
