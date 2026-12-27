"""Load the UCI heart disease dataset."""

import csv

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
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
