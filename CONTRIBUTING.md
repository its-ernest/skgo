# Contributing to SKGo

SKGo is in early development. This document is the source of truth for **how the
repository is laid out** and **the rules for changing it**. Read it before opening
a pull request.

The guiding principle is a scikit-learn-style developer experience on a small,
Go-idiomatic foundation. The public API must stay predictable, explicit, and easy
to compose.

## Package structure

The layout is deliberately **consolidated**: a few packages group related
capabilities instead of one package per algorithm family.

```text
skgo/
    skgo.go                 # core contracts: Estimator, Regressor, Classifier,
                            #   Transformer, Clusterer, Reducer
    options.go              # generic Option[T] + Apply helper
    errors.go               # sentinel errors (ErrNotImplemented, ErrInvalidInput, ErrNotFitted)

    model/                  # EVERY estimator (supervised + unsupervised)
        regression.go       #   LinearRegression (implemented)
        stubs.go            #   Ridge, Lasso, ElasticNet, LogisticRegression,
                            #   KNN, Naive Bayes, SVM, trees, ensembles,
                            #   KMeans, DBSCAN, Hierarchical, PCA (declared)
    transform/              # preprocessing transformers
        scaler.go           #   StandardScaler, MinMaxScaler (implemented)
        encoder.go          #   OneHotEncoder, LabelEncoder (declared)
    evaluate/               # metrics + model selection
        metrics.go          #   MSE, RMSE, MAE, R2, Accuracy, ConfusionMatrix,
                            #   Precision, Recall, F1 (implemented)
        split.go            #   TrainTestSplit, KFold (implemented)
        search.go           #   GridSearchCV, RandomizedSearchCV (declared)
    pipeline/               # Pipeline chaining transformers + a final estimator
    datasets/               # synthetic generators + built-in datasets

    internal/               # NOT importable outside the module
        numerical/          #   Gonum wrappers (matrix build, least squares)
        optimization/       #   gradient descent and other solvers
        validation/         #   shared input checks

    _examples/              # runnable examples (ignored by `go build ./...`)
```

## Core contracts

All estimators implement the interfaces in the root `skgo` package:

| Interface     | Methods                                                        |
|---------------|----------------------------------------------------------------|
| `Estimator`   | `Fit(X [][]float64, y []float64) error`                        |
| `Regressor`   | `Estimator` + `Predict`, `Score` (R^2)                         |
| `Classifier`  | `Estimator` + `Predict` (`[]int`), `Score` (accuracy)          |
| `Transformer` | `Fit`, `Transform`, `FitTransform`                             |
| `Clusterer`   | `Estimator` + `Predict`, `FitPredict`                          |
| `Reducer`     | `Transformer` + `InverseTransform`                             |

Data shapes are fixed: `X` is `[][]float64`, regression targets are `[]float64`,
classification labels are `[]int`.

## Rules

### Structure and placement
1. **One home per capability.** Regressors, classifiers, clusterers, and
   reducers all live in `model/`. Preprocessing lives in `transform/`. Metrics
   and model selection live in `evaluate/`. Do not create a new top-level
   package for a single algorithm.
2. **New top-level packages require discussion.** Add one only for a genuinely
   new capability (for example a future `compose/` or `inspection/`), and only
   after the design is agreed in an issue.
3. **`internal/` is private.** Shared numerical, optimization, and validation
   helpers go there. Nothing under `internal/` may appear in a public signature.

### Naming
4. **No underscores in package or file names.** Use `naivebayes`, not
   `naive_bayes`; `evaluate`, not `model_selection`.
5. **Exported identifiers are Go-idiomatic** (`NewLinearRegression`,
   `WithFitIntercept`) and read naturally at call sites.
6. **Constructors are `New<Type>`** and accept variadic functional options.

### Configuration
7. **Hyperparameters use functional options.** Each estimator defines a private
   config struct and a public `<Type>Option` alias, applied with `skgo.Apply`.
8. **Sensible defaults, overridable.** A zero-value option must still produce a
   usable model.

### Errors
9. **Return errors, never panic** in library code. Wrap with `%w` and the
   sentinel errors from `errors.go` so callers can use `errors.Is`.
10. **Validate input** through `internal/validation` before doing work.
11. **Return `ErrNotFitted`** from `Predict`/`Transform` before `Fit`.

### Numerical computing
12. **Gonum is an implementation detail.** Import it only inside
    `internal/numerical`. Public APIs use plain Go slices.
13. **Prefer established routines** (QR/SVD least squares, etc.) over hand-rolled
    linear algebra.

### Stubs and the roadmap
14. **Declare before implementing.** A planned estimator is added as a stub that
    satisfies its interface and returns `skgo.ErrNotImplemented`. This keeps the
    API reviewable and the tree compiling.
15. **Replace stubs, do not fork them.** When implementing, move the type into a
    focused file (for example `regression.go`) and delete the stub.

### Tests and quality
16. **Every implemented estimator needs a test** in the same package
    (`*_test.go`), covering fit, predict, and at least one error path.
17. **Keep examples runnable** under `_examples/`; update them when APIs change.
18. **Go formatting is mandatory:** `gofmt` clean, `go vet` clean.

### Commits
19. **Small, focused commits** with an imperative subject line
    (`Add Ridge regression`, not `added stuff`).
20. **Do not commit** build artifacts, coverage output, or editor files.

## Adding a new estimator (checklist)

1. Add the type and constructor to `model/` (or the right package), with
   functional options.
2. Implement `Fit`, `Predict`, and `Score` to satisfy the matching `skgo`
   interface.
3. Validate inputs with `internal/validation`; use `internal/numerical` for any
   linear algebra.
4. Add `*_test.go` covering the happy path and an error path.
5. Update the roadmap in `README.md` and, if the public surface changed, the
   example.
6. Run `make all` (fmt-check, vet, build, test) and ensure it is green.

## Definition of done

- `make all` passes.
- New behavior is covered by tests.
- Public API changes are reflected in `README.md` and `_examples/`.
- No new top-level package without prior agreement.