# SKGo

**Classical Machine Learning for Go.**

SKGo is a lightweight, Go-native machine learning library inspired by the developer
experience of [scikit-learn](https://scikit-learn.org/).

It aims to make developing, training, evaluating, and deploying classical machine
learning models straightforward in Go, without requiring Python or external
inference runtimes.

Built with Go and powered by [Gonum](https://gonum.org/), SKGo focuses on
simplicity, portability, and practical machine learning.

> **Status:** Early development. APIs and architecture are subject to change.

## Goals

- Provide a familiar, high-level machine learning API.
- Support classical supervised and unsupervised learning algorithms.
- Keep training and inference entirely within Go.
- Avoid Python dependencies and external inference runtimes.
- Use established numerical libraries instead of reinventing numerical computing.
- Provide sensible defaults while allowing advanced configuration.
- Make trained models easy to serialize, load, and deploy.

## Installation

```bash
go get github.com/its-ernest/skgo
```

## Quick Start

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
)

func main() {
    X := [][]float64{
        {1, 2},
        {2, 1},
        {3, 4},
        {4, 3},
        {5, 5},
    }

    y := []float64{9, 8, 19, 18, 26}

    m := model.NewLinearRegression()

    if err := m.Fit(X, y); err != nil {
        panic(err)
    }

    predictions, err := m.Predict([][]float64{
        {6, 7},
    })
    if err != nil {
        panic(err)
    }

    fmt.Println(predictions) // [34]
}
```

A runnable copy of this example lives in `_examples/quickstart`.

## Algorithms

All estimators live in the `model` package and implement the contracts from the
root `skgo` package.

### Supervised Learning

**Regression**
- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net

**Classification**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machines (SVM)
- Decision Trees

**Ensemble Learning**
- Random Forest
- Gradient Boosting
- Extra Trees

### Unsupervised Learning

**Clustering**
- K-Means
- DBSCAN
- Hierarchical Clustering

**Dimensionality Reduction**
- Principal Component Analysis (PCA)

## API Design

SKGo follows familiar machine learning terminology inspired by scikit-learn.

| Concept | Responsibility |
|---|---|
| Estimator | Common model interface |
| `Fit` | Train a model |
| `Predict` | Generate predictions |
| `Transform` | Transform input data |
| `FitTransform` | Fit and transform data |
| `Score` | Evaluate model performance |
| Pipeline | Chain preprocessing and estimators |
| Transformer | Preprocess or transform data |
| Metrics | Measure model performance |
| Model Selection | Cross-validation and hyperparameter tuning |

The API is Go-idiomatic, with explicit error handling, predictable types, and
functional options for configuration.

## Numerical Computing

SKGo uses [Gonum](https://gonum.org/) for established numerical computing
capabilities: matrix and vector operations, linear algebra, statistics,
optimization, and special functions.

Gonum is an **implementation dependency, not the public interface**. It is
isolated under `internal/numerical` and never appears in the public API. Classical
algorithms that are better expressed through native Go data structures use native
Go implementations.

## Architecture Principles

- **Go-native:** No Python interpreter required.
- **Portable:** No mandatory external inference runtime.
- **Lightweight:** Avoid unnecessary abstractions and dependencies.
- **Composable:** Models, transformers, pipelines, and metrics work together.
- **Predictable:** Explicit errors and consistent behavior.
- **Practical:** Favor efficient implementations over unnecessary complexity.

## Project Structure

SKGo uses a **consolidated** package layout: a few packages group related
capabilities rather than one package per algorithm family. The full layout, the
core contracts, and the contribution rules live in [CONTRIBUTING.md](CONTRIBUTING.md).

At a glance:

```text
skgo/
    model/        # every estimator (supervised + unsupervised)
    transform/    # preprocessing transformers
    evaluate/     # metrics + model selection
    pipeline/     # chain transformers + a final estimator
    datasets/     # synthetic generators + built-in datasets
    internal/     # numerical, optimization, validation (private)
```

## Roadmap

- [x] Establish core estimator interfaces.
- [x] Implement numerical foundations using Gonum.
- [x] Implement Linear Regression.
- [ ] Implement Ridge / Lasso / Elastic Net.
- [ ] Implement Logistic Regression.
- [x] Implement preprocessing scalers (StandardScaler, MinMaxScaler).
- [x] Implement core evaluation metrics and data splitting.
- [ ] Implement K-Nearest Neighbors.
- [ ] Implement Naive Bayes.
- [ ] Implement Decision Trees.
- [ ] Implement Random Forests.
- [ ] Implement model serialization.
- [x] Implement pipelines.
- [ ] Add cross-validation and model selection.
- [ ] Benchmark algorithms and optimize performance.

## Contributing

Contributions, discussions, bug reports, and suggestions are welcome. The project
is in early development; discussions around API design, algorithm implementations,
numerical performance, and architecture are especially valuable.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the package structure, core contracts,
and the rules to follow when changing the codebase.

## License

SKGo is distributed under the [MIT License](LICENSE).

Copyright (c) 2026 SKGo contributors