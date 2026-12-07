# Datasets

`datasets` provides synthetic data generators for examples, tests, and
benchmarks. Use these to experiment with an estimator without loading an
external dataset.

## MakeRegression

`datasets.MakeRegression` generates a synthetic linear-regression dataset drawn
from a random linear model with Gaussian noise.

### When to use it

Use it to create data for experimenting with regressors when you don't have a
real dataset handy.

### Example

```go
package main

import (
    "fmt"

    "github.com/its-ernest/skgo/datasets"
)

func main() {
    X, y, err := datasets.MakeRegression(
        datasets.WithSamples(50),
        datasets.WithFeatures(3),
        datasets.WithNoise(0.1),
        datasets.WithSeed(7),
    )
    if err != nil {
        return
    }

    fmt.Printf("samples=%d features=%d\n", len(X), len(X[0])) // samples=50 features=3
    fmt.Printf("first target = %v\n", y[0])
}
```

### Configuration

| Option | Default | Meaning |
|---|---|---|
| `datasets.WithSamples` | 100 | Number of rows to generate |
| `datasets.WithFeatures` | 10 | Number of columns |
| `datasets.WithNoise` | 0.1 | Standard deviation of additive Gaussian noise |
| `datasets.WithSeed` | 0 | Makes generation deterministic when non-zero |

### Input Requirements

- `Samples` and `Features` must be positive.

### Errors

- `ErrInvalidInput` — `Samples` or `Features` is not positive.

## LoadIris

`datasets.LoadIris` is planned but not yet implemented. It returns
`skgo.ErrNotImplemented`.