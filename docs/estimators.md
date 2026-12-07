# Estimators

This page documents the estimators that are implemented today. Planned
estimators (Ridge, Lasso, LogisticRegression, KNN, Naive Bayes, SVM, trees,
ensembles, clustering, PCA) are declared as stubs that return
`skgo.ErrNotImplemented` and are not documented here.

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