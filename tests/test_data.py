from data_loader import load_dataset, train_test_split
from evaluation import stratified_k_fold

FEATURES = [[i] for i in range(20)]
LABELS = [0] * 10 + [1] * 10


def test_loader_skips_missing_values_and_merges_disease_levels(tmp_path):
    path = tmp_path / "heart.csv"
    path.write_text("63.0,1.0,0\n67.0,?,2\n41.0,0.0,3\n")
    assert load_dataset(path) == ([[63.0, 1.0], [41.0, 0.0]], [0, 1])


def test_split_keeps_every_row_and_the_class_ratio():
    x_train, x_test, y_train, y_test = train_test_split(FEATURES, LABELS)
    assert sorted(x_train + x_test) == FEATURES
    assert (len(y_train), sum(y_train)) == (16, 8)
    assert (len(y_test), sum(y_test)) == (4, 2)


def test_folds_use_every_row_exactly_once():
    folds = stratified_k_fold(LABELS, k=5)
    assert sorted(index for fold in folds for index in fold) == list(range(20))
