# Evaluation

This page documents the metrics and data-splitting utilities that are
implemented today. Planned model-selection tools (GridSearchCV,
RandomizedSearchCV) are declared as stubs that return `skgo.ErrNotImplemented`
and are not documented here.

## Regression Metrics

Use these to measure how well a regressor predicts continuous targets.

| Metric | Function | When to use |
|---|---|---|
| Mean Squared Error | `evaluate.MeanSquaredError` | When large errors should be penalized heavily |
| Root Mean Squared Error | `evaluate.RootMeanSquaredError` | When you want error in the same units as the target |
| Mean Absolute Error | `evaluate.MeanAbsoluteError` | When you want a measure less sensitive to outliers |
| R² | `evaluate.R2` | To compare predictions against predicting the mean |

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/evaluate"
)

func main() {
    yTrue := []float64{1, 2, 3, 4}
    yPred := []float64{1, 2, 3, 5}

    mse, err := evaluate.MeanSquaredError(yTrue, yPred)
    if err != nil {
        return
    }

    r2, err := evaluate.R2(yTrue, yPred)
    if err != nil {
        return
    }

    fmt.Printf("MSE = %.4f\n", mse) // 0.25
    fmt.Printf("R²  = %.4f\n", r2)   // 0.80
}
```

### Input Requirements

- `yTrue` and `yPred` must have the same length and be non-empty.

### Errors

- `ErrInvalidInput` — the slices differ in length or are empty; `R2` is called when `yTrue` has zero total variance.

## Classification Metrics

Use these to measure how well a classifier predicts class labels.

| Metric | Function |
|---|---|
| Accuracy | `evaluate.Accuracy` |
| Confusion matrix | `evaluate.ConfusionMatrix` |
| Precision | `evaluate.Precision` |
| Recall | `evaluate.Recall` |
| F1 | `evaluate.F1` |

Precision, Recall, and F1 are macro-averaged across all labels present in the
data.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/evaluate"
)

func main() {
    yTrue := []int{0, 1, 1, 0, 1}
    yPred := []int{0, 1, 0, 0, 1}

    acc, err := evaluate.Accuracy(yTrue, yPred)
    if err != nil {
        return
    }

    cm, labels, err := evaluate.ConfusionMatrix(yTrue, yPred)
    if err != nil {
        return
    }

    fmt.Printf("Accuracy = %.2f\n", acc) // 0.80
    fmt.Printf("Labels   = %v\n", labels) // [0 1]
    fmt.Printf("Matrix   = %v\n", cm)   // [[2 0] [1 2]]
}
```

### Input Requirements

- `yTrue` and `yPred` must have the same length and be non-empty.

### Errors

- `ErrInvalidInput` — the slices differ in length or are empty.

## Data Splitting

### TrainTestSplit

`evaluate.TrainTestSplit` shuffles the samples and splits them into training
and test sets. Use it to reserve part of your data for evaluating a model the
model did not see during training.

By default 25% of samples are held out for testing. When `WithSeed` is
non-zero, the split is deterministic.

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/evaluate"
)

func main() {
    X := [][]float64{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}}
    y := []float64{1, 2, 3, 4, 5, 6, 7, 8}

    XTrain, XTest, yTrain, yTest, err := evaluate.TrainTestSplit(
        X, y,
        evaluate.WithTestSize(0.25),
        evaluate.WithSeed(1),
    )
    if err != nil {
        return
    }

    fmt.Printf("train=%d test=%d\n", len(XTrain), len(XTest)) // train=6 test=2
}
```

### KFold

`evaluate.KFold` returns the test indices for each of `k` folds. The union of
the folds covers every sample exactly once. Use it for cross-validation: train
on all folds except one, test on the held-out fold, and repeat.

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/evaluate"
)

func main() {
    folds, err := evaluate.KFold(10, 5, 0)
    if err != nil {
        return
    }

    fmt.Printf("folds=%d\n", len(folds)) // 5
}
```

### Input Requirements

- `TrainTestSplit`: `X` must be non-empty and rectangular; `y` must have one target per sample; `TestSize` must be in `(0, 1)`.
- `KFold`: `n` must be positive and `k` must be in `[2, n]`.

### Errors

- `ErrInvalidInput` — malformed `X`/`y`, `TestSize` outside `(0,1)`, or `k` outside `[2, n]`.