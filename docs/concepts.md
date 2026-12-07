# Concepts

SKGo uses familiar machine learning vocabulary, particularly from
scikit-learn. This page explains the core ideas and how they map to Go code.

## Estimator

An estimator is anything that learns from data. In SKGo every estimator
implements the `skgo.Estimator` interface:

```go
type Estimator interface {
    Fit(X [][]float64, y []float64) error
}
```

`Fit` trains the model on features `X` and targets `y`. Each row of `X` is one
sample and each column is one feature. The number of samples in `X` must match
the length of `y`.

## Regressor

A regressor predicts continuous targets, such as a price or a temperature. It
adds `Predict` and `Score` to `Estimator`:

```go
type Regressor interface {
    Estimator
    Predict(X [][]float64) ([]float64, error)
    Score(X [][]float64, y []float64) (float64, error)
}
```

- `Predict` returns one prediction per row of `X`.
- `Score` returns the coefficient of determination R², where 1 is perfect and
  0 means no better than predicting the mean.

## Classifier

A classifier predicts discrete class labels, such as "spam" or "not spam":

```go
type Classifier interface {
    Estimator
    Predict(X [][]float64) ([]int, error)
    Score(X [][]float64, y []int) (float64, error)
}
```

- `Predict` returns one integer class label per row of `X`.
- `Score` returns mean accuracy.

## Transformer

A transformer learns a mapping from data and applies it:

```go
type Transformer interface {
    Fit(X [][]float64) error
    Transform(X [][]float64) ([][]float64, error)
    FitTransform(X [][]float64) ([][]float64, error)
}
```

- `Fit` learns transformation parameters (for example a mean and scale).
- `Transform` applies them to new data.
- `FitTransform` does both in one call.

## Clusterer

A clusterer groups unlabeled samples:

```go
type Clusterer interface {
    Estimator
    Predict(X [][]float64) ([]int, error)
    FitPredict(X [][]float64) ([]int, error)
}
```

## Reducer

A reducer is a transformer that can map data back to the original space, such
as a dimensionality-reduction method:

```go
type Reducer interface {
    Transformer
    InverseTransform(X [][]float64) ([][]float64, error)
}
```

## Data Shapes

SKGo uses plain Go slices, not Gonum matrix types, in its public API:

- `X [][]float64` — one row per sample, one column per feature.
- Regression targets: `y []float64`, one value per sample.
- Classification labels: `y []int`, one label per sample.

The number of samples in `X` must always match the number of targets or labels
in `y`.

## Functional Options

Hyperparameters are configured with functional options. A constructor accepts
variadic options, for example:

```go
m := model.NewLinearRegression(model.WithFitIntercept(true))
```

Each option controls one setting and has a documented default.

## Errors

Library code returns errors; it never panics. Common failures include:

- Empty or malformed feature data (`ErrInvalidInput`).
- Mismatched feature and target lengths (`ErrInvalidInput`).
- Calling `Predict` or `Transform` before `Fit` (`ErrNotFitted`).

Handle errors idiomatically:

```go
if err := m.Fit(X, y); err != nil {
    return fmt.Errorf("train model: %w", err)
}
```

## Scenarios

| Scenario | Relevant functionality |
|---|---|
| Predicting house prices | Regression (`model.LinearRegression`) |
| Preparing inconsistent input data | Preprocessing (`transform.StandardScaler`) |
| Evaluating prediction quality | Metrics (`evaluate.R2`, `evaluate.MeanSquaredError`) |
| Splitting data for evaluation | `evaluate.TrainTestSplit` |