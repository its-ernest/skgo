# Preprocessing

This page documents the transformers that are implemented today.

All transformers implement `skgo.Transformer`:

```go
type Transformer interface {
    Fit(X [][]float64) error
    Transform(X [][]float64) ([][]float64, error)
    FitTransform(X [][]float64) ([][]float64, error)
}
```

Note: `OneHotEncoder` and `LabelEncoder` work with string data and have
slightly different signatures (see below).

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

## OneHotEncoder

### What it does

`transform.OneHotEncoder` encodes categorical features as a one-hot numeric
matrix. Each feature column is treated as a categorical variable. During `Fit`,
the encoder learns the unique categories present in each column. During
`Transform`, each category is replaced with a one-hot vector (1 for the
category, 0 for others). The output matrix has one column per category per
original feature.

### When to use it

Use it when you have categorical features (e.g., "red", "blue", "green") that
need to be converted to numeric form for a model.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/transform"
)

func main() {
    X := [][]string{
        {"red", "small"},
        {"blue", "large"},
        {"green", "medium"},
        {"red", "large"},
    }

    enc := transform.NewOneHotEncoder()
    encoded, err := enc.FitTransform(X)
    if err != nil {
        return
    }

    fmt.Println(encoded)
    // 3 colors + 3 sizes = 6 columns
    // Categories are sorted alphabetically: blue, green, red | large, medium, small
}
```

### Configuration

None.

### Input Requirements

- `X` must be non-empty and rectangular (every row has the same number of columns).
- Values are strings representing categories.

### Errors

- `ErrInvalidInput` — `X` is empty or ragged; `Transform` is called with the wrong number of features.
- `ErrNotFitted` — `Transform` is called before `Fit`.

### Methods

- `Fit(X [][]string) error` — learn categories from data
- `Transform(X [][]string) ([][]float64, error)` — one-hot encode
- `FitTransform(X [][]string) ([][]float64, error)` — fit and transform in one call
- `Categories() [][]string` — return learned categories per feature

### Unknown Categories

Categories not seen during `Fit` are encoded as all zeros (no column gets a 1).
This allows the encoder to handle new data gracefully without errors.

## LabelEncoder

### What it does

`transform.LabelEncoder` maps string labels to contiguous integers (0, 1, 2, ...)
and back. During `Fit`, the encoder learns the unique labels and assigns each
an integer index. `Transform` converts labels to their indices.
`InverseTransform` converts indices back to labels.

### When to use it

Use it to convert string class labels (e.g., "spam", "ham") to integers
required by classifiers, or to convert integer predictions back to readable
labels.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/transform"
)

func main() {
    y := []string{"spam", "ham", "spam", "ham", "spam"}

    enc := transform.NewLabelEncoder()
    encoded, err := enc.FitTransform(y)
    if err != nil {
        return
    }

    fmt.Println(encoded)      // [1 0 1 0 1] (ham=0, spam=1 alphabetically)
    fmt.Println(enc.Classes()) // [ham spam]

    decoded, _ := enc.InverseTransform(encoded)
    fmt.Println(decoded)      // [spam ham spam ham spam]
}
```

### Configuration

None.

### Input Requirements

- `y` must be a non-empty slice of strings.

### Errors

- `ErrInvalidInput` — `y` is empty; `Transform` encounters an unknown label; `InverseTransform` receives an out-of-bounds index.
- `ErrNotFitted` — `Transform` or `InverseTransform` is called before `Fit`.

### Methods

- `Fit(y []string) error` — learn label mapping
- `Transform(y []string) ([]int, error)` — encode labels to integers
- `InverseTransform(y []int) ([]string, error)` — decode integers to labels
- `FitTransform(y []string) ([]int, error)` — fit and transform in one call
- `Classes() []string` — return sorted unique labels

## Using with a Pipeline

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