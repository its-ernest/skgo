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
	TestSize float64
	// Seed makes the shuffle deterministic when non-zero.
	Seed int64
}

// SplitOption configures a TrainTestSplit.
type SplitOption = skgo.Option[SplitConfig]

// WithTestSize sets the held-out fraction. Defaults to 0.25.
func WithTestSize(v float64) SplitOption { return func(c *SplitConfig) { c.TestSize = v } }

// WithSeed sets the random seed for reproducible splits.
func WithSeed(v int64) SplitOption { return func(c *SplitConfig) { c.Seed = v } }

// TrainTestSplit shuffles the samples and splits them into train and test sets.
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
