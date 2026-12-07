// Package datasets provides synthetic data generators and small built-in
// datasets for examples, tests, and benchmarks.
//
// Use these generators to quickly create data when you want to experiment with
// an estimator without loading an external dataset.
package datasets

import (
	"fmt"
	"math/rand"

	"github.com/its-ernest/skgo"
)

// RegressionConfig configures MakeRegression.
type RegressionConfig struct {
	// Samples is the number of rows to generate. Defaults to 100.
	Samples int
	// Features is the number of columns. Defaults to 10.
	Features int
	// Noise is the standard deviation of the additive Gaussian noise. Defaults
	// to 0.1. Larger values make the target less predictable.
	Noise float64
	// Seed makes generation deterministic when non-zero. Use the same seed to
	// reproduce the same dataset.
	Seed int64
}

// RegressionOption configures MakeRegression. Constructors accept variadic
// options so dataset generation can be customized without changing the call
// signature.
type RegressionOption = skgo.Option[RegressionConfig]

// WithSamples sets the number of samples.
func WithSamples(v int) RegressionOption { return func(c *RegressionConfig) { c.Samples = v } }

// WithFeatures sets the number of features.
func WithFeatures(v int) RegressionOption { return func(c *RegressionConfig) { c.Features = v } }

// WithNoise sets the noise standard deviation.
func WithNoise(v float64) RegressionOption { return func(c *RegressionConfig) { c.Noise = v } }

// WithSeed sets the random seed.
func WithSeed(v int64) RegressionOption { return func(c *RegressionConfig) { c.Seed = v } }

// MakeRegression generates a synthetic linear-regression dataset drawn from a
// random linear model with Gaussian noise.
//
// Use MakeRegression to create data for experimenting with regressors. X is a
// matrix with one row per sample and one column per feature. y is the target,
// one value per sample, computed as a random linear combination of the features
// plus Gaussian noise.
//
// By default MakeRegression generates 100 samples with 10 features and 0.1
// noise. Use the With* options to control size, noise, and determinism.
//
// Returns X, y, and an error. Returns ErrInvalidInput when samples or features
// is not positive.
func MakeRegression(opts ...RegressionOption) (X [][]float64, y []float64, err error) {
	cfg := RegressionConfig{Samples: 100, Features: 10, Noise: 0.1}
	skgo.Apply(&cfg, opts)
	if cfg.Samples <= 0 || cfg.Features <= 0 {
		return nil, nil, fmt.Errorf("%w: samples and features must be positive", skgo.ErrInvalidInput)
	}

	r := rand.New(rand.NewSource(cfg.Seed))
	weights := make([]float64, cfg.Features)
	for i := range weights {
		weights[i] = r.NormFloat64()
	}
	intercept := r.NormFloat64()

	X = make([][]float64, cfg.Samples)
	y = make([]float64, cfg.Samples)
	for i := 0; i < cfg.Samples; i++ {
		X[i] = make([]float64, cfg.Features)
		var pred = intercept
		for j := 0; j < cfg.Features; j++ {
			v := r.NormFloat64()
			X[i][j] = v
			pred += weights[j] * v
		}
		y[i] = pred + r.NormFloat64()*cfg.Noise
	}
	return X, y, nil
}

// LoadIris returns the classic Iris dataset (planned).
//
// It is not yet implemented and returns ErrNotImplemented. Call it only once
// the dataset loader is added to the roadmap.
func LoadIris() (X [][]float64, y []int, err error) {
	return nil, nil, skgo.ErrNotImplemented
}
