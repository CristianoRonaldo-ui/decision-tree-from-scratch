"""Train and evaluate the decision tree from the command line."""

import argparse
from statistics import mean, stdev

from data_loader import FEATURE_NAMES, load_dataset, train_test_split
from evaluation import cross_validate
from metrics import classification_report, confusion_matrix
from tree import build_tree, format_tree, predict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/heart.csv")
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--show-tree", action="store_true")
    parser.add_argument(
        "--compare-depths",
        type=int,
        metavar="N",
        help="cross-validate depths 1 to N on the training set and exit",
    )
    return parser.parse_args()


def compare_depths(features, labels, deepest):
    """Print the cross-validated accuracy of each depth."""
    print("depth  mean   std")
    for depth in range(1, deepest + 1):
        reports = cross_validate(features, labels, depth)
        scores = [report["accuracy"] for report in reports]
        print(f"{depth:5} {mean(scores):.3f} {stdev(scores):.3f}")


def main():
    args = parse_args()
    features, labels = load_dataset(args.data)
    x_train, x_test, y_train, y_test = train_test_split(features, labels)

    if args.compare_depths:
        compare_depths(x_train, y_train, args.compare_depths)
        return

    tree = build_tree(x_train, y_train, args.max_depth)
    if args.show_tree:
        print(format_tree(tree, FEATURE_NAMES))

    predictions = predict(tree, x_test)
    tp, fp, fn, tn = confusion_matrix(y_test, predictions)
    print(f"Train size: {len(y_train)} | Test size: {len(y_test)}")
    print(f"TP: {tp}  FP: {fp}  FN: {fn}  TN: {tn}")
    for name, value in classification_report(y_test, predictions).items():
        print(f"{name:9} {value:.4f}")


if __name__ == "__main__":
    main()
