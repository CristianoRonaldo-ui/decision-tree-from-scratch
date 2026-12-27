"""Compare the from-scratch tree with scikit-learn on the same test set."""

from sklearn.tree import DecisionTreeClassifier

from data_loader import load_dataset, train_test_split
from metrics import classification_report
from tree import build_tree, predict


def main():
    features, labels = load_dataset("data/heart.csv")
    x_train, x_test, y_train, y_test = train_test_split(features, labels)

    print("depth  ours  sklearn  same predictions")
    for depth in range(1, 11):
        ours = predict(build_tree(x_train, y_train, depth), x_test)

        model = DecisionTreeClassifier(max_depth=depth, random_state=0)
        theirs = model.fit(x_train, y_train).predict(x_test).tolist()

        our_accuracy = classification_report(y_test, ours)["accuracy"]
        their_accuracy = classification_report(y_test, theirs)["accuracy"]
        same = sum(a == b for a, b in zip(ours, theirs))
        print(
            f"{depth:5} {our_accuracy:.3f}    {their_accuracy:.3f}"
            f"  {same}/{len(y_test)}"
        )


if __name__ == "__main__":
    main()
