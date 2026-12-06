// Package optimization provides small first-order optimizers used by the
// estimator packages. It is an internal implementation detail.
package optimization

import "math"

// Options configures a gradient-descent run.
type Options struct {
	// LearningRate is the step size. Must be positive; defaults to 0.01.
	LearningRate float64
	// Iterations is the maximum number of epochs. Defaults to 1000.
	Iterations int
	// Tolerance stops early when the largest parameter update is below this
	// value. Defaults to 1e-9.
	Tolerance float64
}

func (o *Options) withDefaults() {
	if o.LearningRate <= 0 {
		o.LearningRate = 0.01
	}
	if o.Iterations <= 0 {
		o.Iterations = 1000
	}
	if o.Tolerance <= 0 {
		o.Tolerance = 1e-9
	}
}

// BatchGradientDescent minimizes an objective given its gradient function.
// params is updated in place and returned for convenience.
func BatchGradientDescent(params []float64, grad func(params []float64) []float64, opts Options) []float64 {
	opts.withDefaults()
	for iter := 0; iter < opts.Iterations; iter++ {
		g := grad(params)
		maxUpdate := 0.0
		for i := range params {
			update := opts.LearningRate * g[i]
			params[i] -= update
			if a := math.Abs(update); a > maxUpdate {
				maxUpdate = a
			}
		}
		if maxUpdate < opts.Tolerance {
			break
		}
	}
	return params
}
