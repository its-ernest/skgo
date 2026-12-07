# Preprocessing

This page documents the transformers that are implemented today. Planned
transformers (OneHotEncoder, LabelEncoder) are declared as stubs that return
`skgo.ErrNotImplemented` and are not documented here.

All transformers implement `skgo.Transformer`:

```go
type Transformer interface {
    Fit(X [][]float64) error
    Transform(X [][]float64) ([][]float64, error)
    FitTransform(X [][]float64) ([][]float64, error)
}
```

## StandardScaler

### What it does

`transform.StandardScaler` standardizes features by removing the mean and
scaling to unit variance. For each feature it computes the mean and standard
deviation, then replaces each value `x` with `(x - mean) / scale`.

### When to use it

Use it when features have different scales and you want each to contribute
comparably to a model. A typical scenario: preparing inconsistent input data
before training a distance-based or linear model.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/transform"
)

func main() {
    X := [][]float64{
        {1, 10},
        {2, 20},
        {3, 30},
    }

    scaler := transform.NewStandardScaler()
    scaled, err := scaler.FitTransform(X)
    if err != nil {
        return
    }

    fmt.Println(scaled)
    // Each column now has mean 0 and unit variance.
}
```

### Input Requirements

- `X` must be non-empty and rectangular.
- Values must be finite.

### Errors

- `ErrInvalidInput` — `X` is empty, ragged, or non-finite; `Transform` is called with the wrong number of features.
- `ErrNotFitted` — `Transform` is called before `Fit`.

## MinMaxScaler

### What it does

`transform.MinMaxScaler` scales features to the `[0, 1]` range. For each
feature it computes the minimum and maximum, then replaces each value `x` with
`(x - min) / (max - min)`.

### When to use it

Use it when you need bounded feature values, for example when feeding data into
a distance-based model.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/transform"
)

func main() {
    X := [][]float64{
        {1, 10},
        {2, 20},
        {3, 30},
    }

    scaler := transform.NewMinMaxScaler()
    scaled, err := scaler.FitTransform(X)
    if err != nil {
        return
    }

    fmt.Println(scaled)
    // Each column is now within [0, 1].
}
```

### Input Requirements and Errors

Same as StandardScaler: `X` must be non-empty, rectangular, and finite;
`Transform` requires `Fit` first and the same number of features.

### Using with a Pipeline

Chain a scaler with an estimator so preprocessing stays consistent between
training and inference:

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
    "github.com/its-ernest/skgo/pipeline"
    "github.com/its-ernest/skgo/transform"
)

func main() {
    X := [][]float64{{1, 2}, {2, 1}, {3, 4}}
    y := []float64{3, 5, 7}

    p := pipeline.New(
        model.NewLinearRegression(),
        pipeline.Step{
            Name:        "scale",
            Transformer: transform.NewStandardScaler(),
        },
    )

    if err := p.Fit(X, y); err != nil {
        return
    }

    predictions, err := p.Predict([][]float64{{4, 3}})
    if err != nil {
        return
    }

    fmt.Println(predictions)
}
```