# Pipelines

`pipeline.Pipeline` chains transformers and a final estimator into a single
object, so preprocessing and prediction stay consistent between training and
inference.

## When to use it

Use a pipeline when you want to apply the same transformations at fit time and
predict time without managing them separately. A typical scenario: scale
features before fitting a regression model.

## Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/model"
    "github.com/its-ernest/skgo/pipeline"
    "github.com/its-ernest/skgo/transform"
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

    predictions, err := p.Predict([][]float64{
        {6, 7},
    })
    if err != nil {
        return
    }

    fmt.Println(predictions) // [34]
}
```

## How It Works

- `Fit` transforms `X` through every step, then fits the final estimator on the
  transformed data.
- `Transform`, `Predict`, `PredictLabels`, and `Score` apply the same
  transformations before delegating to the final estimator.

## Configuration

A `pipeline.Step` has two fields:

| Field | Meaning |
|---|---|
| `Name` | Optional label used in error messages |
| `Transformer` | The `skgo.Transformer` applied by this step |

Steps are applied in the order provided to `pipeline.New`.

## Input Requirements

- `X` must be non-empty and rectangular.
- Every step must have a non-nil `Transformer`.
- The number of features must match what each step and the final estimator expect.

## Errors

- `ErrInvalidInput` — `X` is malformed, a step has a nil transformer, or the number of features is wrong.
- `ErrNotFitted` — `Transform`, `Predict`, `PredictLabels`, or `Score` is called before `Fit`.
- An error describing that the final estimator is not a regressor or classifier, when the wrong accessor is used.