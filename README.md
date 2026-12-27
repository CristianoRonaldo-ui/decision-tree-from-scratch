# Decision Tree From Scratch

A decision tree classifier written in pure Python that predicts heart disease from 13 clinical measurements. No NumPy or scikit-learn in the model; scikit-learn is only used as a benchmark.

**At the selected depth of 4, it makes the same prediction as scikit-learn for all 59 test patients.**

## Results

Test set of 59 patients, `max_depth = 4`:

| Metric | Value |
|---|---|
| Accuracy | 0.7119 |
| Precision | 0.7500 |
| Recall | 0.5556 |
| F1 | 0.6383 |

The main weakness is recall: the tree misses 12 of the 27 patients with heart disease.

### Overfitting

| Depth | Train accuracy | Test accuracy |
|---|---|---|
| 1 | 0.761 | 0.780 |
| 4 | 0.878 | 0.712 |
| 9 | 1.000 | 0.695 |

At depth 9 the tree memorizes every training patient without getting better on new ones.

### Choosing the depth

I chose the depth with 5-fold cross-validation on the training set, not with the test set. Depth 5 scored best (0.781 ± 0.045), but depth 4 (0.764 ± 0.033) is within one standard error, so I kept the simpler tree.

### Compared with scikit-learn

| Depth | From scratch | scikit-learn | Same predictions |
|---|---|---|---|
| 1 | 0.780 | 0.780 | 59/59 |
| 2 | 0.644 | 0.644 | 59/59 |
| 3 | 0.712 | 0.712 | 59/59 |
| 4 | 0.712 | 0.712 | 59/59 |
| 5 | 0.729 | 0.729 | 55/59 |

Deeper trees can differ because several splits may tie, and the two implementations break ties differently.

## How to Run

```bash
git clone https://github.com/CristianoRonaldo-ui/decision-tree-from-scratch.git
cd decision-tree-from-scratch
python src/cli.py
```

| Option | Meaning |
|---|---|
| `--max-depth 3` | Limit the depth of the tree (default 4) |
| `--show-tree` | Print the learned rules |
| `--compare-depths 10` | Cross-validate depths 1 to 10 |
| `--data PATH` | Use another data file in the same format |

Run the tests and the benchmark:

```bash
pip install -r requirements.txt
python -m pytest
python src/compare_sklearn.py
```

## Example Rules

Part of the output of `python src/cli.py --max-depth 3 --show-tree`:

```
if thal <= 4.5:
    if oldpeak <= 1.7:
        ...
    else:
        if age <= 43.5:
            predict 0
        else:
            predict 1
```

## How It Works

1. Measure how mixed a group is with Gini impurity: `1 - sum(p²)`
2. Try every feature and every midpoint between neighbouring values
3. Keep the question that reduces the impurity the most
4. Repeat on both halves with recursion until the group is pure or the depth limit is reached
5. Predict by following the questions down to a leaf

## Complexity

With `n` patients, `d` features and depth `D`:

| Step | Time |
|---|---|
| Training | O(D · d · n²) |
| Predicting one patient | O(D) |

Sorting each feature once per node and updating the class counts step by step would reduce the n² to n log n.

## What I Learned

- How recursion builds, walks and prints a tree with the same pattern
- Why perfect training accuracy can be a warning sign
- Why the test set should not be used to choose the depth
- Why trees do not need feature scaling
- Why single trees are unstable: removing 59 patients changed the questions on the second level

## Dataset

[Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland), UCI Machine Learning Repository, by Janosi, Steinbrunn, Pfisterer and Detrano. 303 patients; 6 rows with missing values are skipped.

This is a learning project and is not intended for medical use.
