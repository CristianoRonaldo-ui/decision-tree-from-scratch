"""Load the UCI heart disease dataset."""

import csv
import random

FEATURE_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
MISSING_VALUE = "?"


def load_dataset(path):
    """Return (features, labels), skipping rows with missing values."""
    features = []
    labels = []

    with open(path, newline="") as file:
        for row in csv.reader(file):
            if not row or MISSING_VALUE in row:
                continue
            features.append([float(value) for value in row[:-1]])
            labels.append(1 if int(row[-1]) > 0 else 0)

    return features, labels


def train_test_split(features, labels, test_ratio=0.2, seed=42):
    """Split the data while keeping the class ratio in both sets."""
    rng = random.Random(seed)
    train_indices = []
    test_indices = []

    for label in sorted(set(labels)):
        indices = [i for i, y in enumerate(labels) if y == label]
        rng.shuffle(indices)
        cut = round(len(indices) * test_ratio)
        test_indices += indices[:cut]
        train_indices += indices[cut:]

    x_train = [features[i] for i in train_indices]
    x_test = [features[i] for i in test_indices]
    y_train = [labels[i] for i in train_indices]
    y_test = [labels[i] for i in test_indices]
    return x_train, x_test, y_train, y_test
