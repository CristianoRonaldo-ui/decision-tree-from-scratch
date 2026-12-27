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


def predict_one(node, row):
    """Follow the questions down to a leaf and return its label."""
    if "prediction" in node:
        return node["prediction"]

    if row[node["feature_index"]] <= node["threshold"]:
        return predict_one(node["left"], row)
    return predict_one(node["right"], row)


def predict(tree, features):
    """Return one predicted label for each row."""
    return [predict_one(tree, row) for row in features]


def format_tree(node, feature_names, indent=""):
    """Return the tree as readable if/else rules."""
    if "prediction" in node:
        label = node["prediction"]
        return f"{indent}predict {label}"

    name = feature_names[node["feature_index"]]
    threshold = node["threshold"]
    deeper = indent + "    "
    return "\n".join(
        [
            f"{indent}if {name} <= {threshold:g}:",
            format_tree(node["left"], feature_names, deeper),
            f"{indent}else:",
            format_tree(node["right"], feature_names, deeper),
        ]
    )
