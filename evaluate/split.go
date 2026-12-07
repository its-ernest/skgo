package evaluate

import (
	"fmt"
	"math/rand"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/validation"
)

// SplitConfig configures TrainTestSplit.
type SplitConfig struct {
	// TestSize is the fraction of samples held out for testing, in (0,1).
	// Defaults to 0.25.
	TestSize float64
	// Seed makes the shuffle deterministic when non-zero. Use the same seed to
	// reproduce the same split.
	Seed int64
}

// SplitOption configures a TrainTestSplit. Constructors accept variadic
// options so split behavior can be overridden without changing the call
// signature.
type SplitOption = skgo.Option[SplitConfig]

// WithTestSize sets the held-out fraction. Defaults to 0.25. Must be in (0,1).
func WithTestSize(v float64) SplitOption { return func(c *SplitConfig) { c.TestSize = v } }

// WithSeed sets the random seed for reproducible splits.
func WithSeed(v int64) SplitOption { return func(c *SplitConfig) { c.Seed = v } }

// TrainTestSplit shuffles the samples and splits them into training and test
// sets.
//
// Use TrainTestSplit to reserve part of your data for evaluating a model that
// the model did not see during training. By default 25% of samples are held
// out for testing. When Seed is non-zero, the split is deterministic.
//
// X must be a non-empty rectangular matrix and y must contain one target per
// sample. Both must have the same length.
//
// Returns XTrain, XTest, yTrain, yTest and an error. Returns ErrInvalidInput
// when X or y is malformed, or when TestSize is not in (0,1).
func TrainTestSplit(X [][]float64, y []float64, opts ...SplitOption) (XTrain, XTest [][]float64, yTrain, yTest []float64, err error) {
	if err := validation.Matrix(X); err != nil {
		return nil, nil, nil, nil, err
	}
	if err := validation.Target(X, y); err != nil {
		return nil, nil, nil, nil, err
	}
	cfg := SplitConfig{TestSize: 0.25}
	skgo.Apply(&cfg, opts)
	if cfg.TestSize <= 0 || cfg.TestSize >= 1 {
		return nil, nil, nil, nil, fmt.Errorf("%w: test size must be in (0,1)", skgo.ErrInvalidInput)
	}

	n := len(X)
	r := rand.New(rand.NewSource(cfg.Seed))
	perm := r.Perm(n)
	nTest := int(float64(n) * cfg.TestSize)
	if nTest < 1 {
		nTest = 1
	}
	if nTest >= n {
		nTest = n - 1
	}

	XTrain = make([][]float64, 0, n-nTest)
	yTrain = make([]float64, 0, n-nTest)
	XTest = make([][]float64, 0, nTest)
	yTest = make([]float64, 0, nTest)
	for i, idx := range perm {
		if i < nTest {
			XTest = append(XTest, X[idx])
			yTest = append(yTest, y[idx])
		} else {
			XTrain = append(XTrain, X[idx])
			yTrain = append(yTrain, y[idx])
		}
	}
	return XTrain, XTest, yTrain, yTest, nil
}

// KFold returns the test indices for each of k folds. The union of the folds
// covers every sample exactly once.
//
// Use KFold for cross-validation: train on all folds except one, test on the
// held-out fold, and repeat for each fold. The samples are shuffled before
// splitting. When seed is non-zero, the folds are deterministic.
//
// n is the number of samples and k is the number of folds, which must be in
// [2, n].
//
// Returns ErrInvalidInput when n is not positive or k is outside [2, n].
func KFold(n, k int, seed int64) ([][]int, error) {
	if n <= 0 {
		return nil, fmt.Errorf("%w: sample count must be positive", skgo.ErrInvalidInput)
	}
	if k <= 1 || k > n {
		return nil, fmt.Errorf("%w: k must be in [2, n]", skgo.ErrInvalidInput)
	}
	r := rand.New(rand.NewSource(seed))
	perm := r.Perm(n)
	folds := make([][]int, k)
	for i, idx := range perm {
		fold := i % k
		folds[fold] = append(folds[fold], idx)
	}
	return folds, nil
}
