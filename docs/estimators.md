# Estimators

This page documents the estimators that are implemented today. Planned
estimators (Ridge, Lasso, KNN, Naive Bayes, SVM, trees, ensembles, clustering,
PCA) are declared as stubs that return `skgo.ErrNotImplemented` and are not
documented here.

## Linear Regression

### What it does

`model.LinearRegression` fits a linear model with coefficients and an
intercept that minimize the residual sum of squares between the predictions
and the target.

### When to use it

Use it when you expect the target to change linearly with the features. A
typical scenario: predicting house prices from features such as square footage
and number of bedrooms.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
)

func main() {
    // One row per sample, one column per feature.
    X := [][]float64{
        {1, 2},
        {2, 1},
        {3, 4},
        {4, 3},
        {5, 5},
    }

    // One target per sample.
    y := []float64{9, 8, 19, 18, 26}

    m := model.NewLinearRegression()

    if err := m.Fit(X, y); err != nil {
        return
    }

    predictions, err := m.Predict([][]float64{
        {6, 7},
    })
    if err != nil {
        return
    }

    fmt.Println(predictions) // [34]
    fmt.Println(m.Coef())    // fitted coefficients
    fmt.Println(m.Intercept()) // fitted intercept
}
```

### Configuration

| Option | Default | Meaning |
|---|---|---|
| `model.WithFitIntercept(true)` | true | Fit an intercept term. Set false to force the line through the origin. |

### Input Requirements

- `X` must be non-empty and rectangular (every row has the same number of columns).
- `y` must have one value per sample.
- Values must be finite (no NaN or Inf).

### Errors

- `ErrInvalidInput` — `X` is empty, ragged, non-finite, or `X` and `y` have different lengths; `Predict` or `Score` is called with the wrong number of features; `Score` is called with zero total variance in `y`.
- `ErrNotFitted` — `Predict` or `Score` is called before `Fit`.

### Limitations

- Ordinary least squares only. No regularization (Ridge/Lasso/Elastic Net are planned).
- `Score` requires at least two distinct target values (non-zero variance).

## Logistic Regression

### What it does

`model.LogisticRegression` fits a logistic regression model for binary or
multiclass classification using gradient descent with optional L2
regularization.

For binary classification, it learns a single decision boundary using the
logistic sigmoid function. For multiclass, it uses one-vs-rest: one binary
classifier per class, and predicts the class with the highest probability.

Probability estimates are available via `PredictProba`.

### When to use it

Use it when the target is a category (binary or multiclass) and you want
interpretable probability estimates. A typical scenario: predicting whether a
customer will purchase a product based on their age and income, or classifying
iris species from sepal and petal measurements.

### Example: Binary Classification

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
)

func main() {
    // One row per sample, one column per feature.
    X := [][]float64{
        {25, 30}, {30, 40}, {35, 50}, {40, 60}, {45, 70},
        {20, 20}, {22, 25}, {28, 30}, {30, 35}, {32, 38},
    }

    // One class label per sample (0 or 1).
    y := []int{1, 1, 1, 1, 1, 0, 0, 0, 0, 0}

    m := model.NewLogisticRegression(
        model.WithMaxIter(2000),
        model.WithLearningRate(0.1),
    )

    if err := m.Fit(X, y); err != nil {
        return
    }

    predictions, err := m.Predict([][]float64{
        {27, 45}, // likely class 1
        {24, 22}, // likely class 0
    })
    if err != nil {
        return
    }

    // Get probability estimates
    probs, err := m.PredictProba([][]float64{
        {27, 45},
        {24, 22},
    })
    if err != nil {
        return
    }

    fmt.Println(predictions) // [1 0]
    fmt.Println(probs)       // [[0.02 0.98] [0.91 0.09]]
}
```

### Example: Multiclass Classification

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
)

func main() {
    // Three classes with distinct feature regions.
    X := [][]float64{
        {1, 1}, {2, 1}, {1, 2}, // class 0
        {5, 5}, {6, 5}, {5, 6}, // class 1
        {9, 1}, {10, 1}, {9, 2}, // class 2
    }
    y := []int{0, 0, 0, 1, 1, 1, 2, 2, 2}

    m := model.NewLogisticRegression(
        model.WithMaxIter(3000),
        model.WithLearningRate(0.1),
    )

    if err := m.Fit(X, y); err != nil {
        return
    }

    preds, _ := m.Predict([][]float64{{1, 1}, {5, 5}, {9, 1}})
    probs, _ := m.PredictProba([][]float64{{1, 1}, {5, 5}, {9, 1}})

    fmt.Println(preds) // [0 1 2]
    fmt.Println(probs) // probabilities for each class
}
```

### Configuration

| Option | Default | Meaning |
|---|---|---|
| `model.WithFitIntercept(true)` | true | Fit an intercept term. Set false to force the decision boundary through the origin. |
| `model.WithMaxIter(1000)` | 1000 | Maximum gradient descent iterations. |
| `model.WithTol(1e-4)` | 1e-4 | Convergence tolerance. Stops when the largest parameter update is below this value. |
| `model.WithL2(0)` | 0 | L2 regularization strength (lambda). Larger values shrink coefficients towards zero. |
| `model.WithLearningRate(0.1)` | 0.1 | Gradient descent step size. |

### Input Requirements

- `X` must be non-empty and rectangular (every row has the same number of columns).
- `y` must contain one non-negative integer class label per sample (0, 1, ..., K-1).
- Values must be finite (no NaN or Inf).
- At least 2 distinct classes are required.

### Errors

- `ErrInvalidInput` — `X` is empty, ragged, non-finite, or `X` and `y` have different lengths; `y` contains negative labels; fewer than 2 classes; `Predict`, `PredictProba`, or `Score` is called with the wrong number of features.
- `ErrNotFitted` — `Predict`, `PredictProba`, or `Score` is called before `Fit`.

### Methods

- `Fit(X [][]float64, y []int) error` — train the model
- `Predict(X [][]float64) ([]int, error)` — predict class labels
- `PredictProba(X [][]float64) ([][]float64, error)` — predict class probabilities
- `Score(X [][]float64, y []int) (float64, error)` — mean accuracy
- `Classes() []int` — sorted unique class labels
- `Coef() [][]float64` — fitted coefficients (one row per class, or single row for binary)
- `Intercept() []float64` — fitted intercepts (one per class)

### Limitations

- Uses gradient descent (not a closed-form solution), so convergence depends on learning rate and data scaling.
- One-vs-rest for multiclass may not calibrate probabilities perfectly across classes.
- No L1 regularization (planned).
- For best results, scale features with `transform.StandardScaler` before fitting.