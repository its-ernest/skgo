# Getting Started

SKGo is a lightweight, Go-native machine learning library inspired by
scikit-learn. It trains and runs classical models entirely in Go, with no
Python or external inference runtime required.

## Install

```bash
go get github.com/its-ernest/skgo
```

## Quick Start

Fit a linear regression model and predict a target value:

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
)

func main() {
    // Each row is one sample; each column is one feature.
    X := [][]float64{
        {1, 2},
        {2, 1},
        {3, 4},
        {4, 3},
        {5, 5},
    }

    // Each target value corresponds to one sample.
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
}
```

## What You Can Use Today

| Capability | Package | Status |
|---|---|---|
| Core contracts (Estimator, Regressor, Classifier, Transformer, Clusterer, Reducer) | skgo | Implemented |
| Linear regression | model | Implemented |
| Feature scaling (StandardScaler, MinMaxScaler) | transform | Implemented |
| Regression metrics (MSE, RMSE, MAE, R²) | evaluate | Implemented |
| Classification metrics (Accuracy, ConfusionMatrix, Precision, Recall, F1) | evaluate | Implemented |
| Train/test split and K-fold split | evaluate | Implemented |
| Pipelines (transformers + a final estimator) | pipeline | Implemented |
| Synthetic regression data (MakeRegression) | datasets | Implemented |

Everything else on the roadmap is declared as a planned stub and returns
`skgo.ErrNotImplemented` until implemented.

## Learn More

- [Concepts](concepts.md) — estimator, fit, predict, transform, and related terms.
- [Estimators](estimators.md) — linear regression.
- [Preprocessing](preprocessing.md) — feature scaling.
- [Evaluation](evaluation.md) — metrics and data splitting.
- [Pipelines](pipelines.md) — chaining transformers and estimators.
- [Datasets](datasets.md) — synthetic data generators.