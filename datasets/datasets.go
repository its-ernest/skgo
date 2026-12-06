// Package datasets provides synthetic data generators and small built-in
// datasets for examples, tests, and benchmarks.
package datasets

import (
	"fmt"
	"math/rand"

	"github.com/its-ernest/skgo"
)

// RegressionConfig configures MakeRegression.
type RegressionConfig struct {
	// Samples is the number of rows to generate.
	Samples int
	// Features is the number of columns.
	Features int
	// Noise is the standard deviation of the additive Gaussian noise.
	Noise float64
	// Seed makes generation deterministic when non-zero.
	Seed int64
}

// RegressionOption configures MakeRegression.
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
func LoadIris() (X [][]float64, y []int, err error) {
	return nil, nil, skgo.ErrNotImplemented
}
