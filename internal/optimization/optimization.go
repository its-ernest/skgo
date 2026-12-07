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
	// L2Regularization is the L2 penalty coefficient (lambda). Defaults to 0
	// (no regularization).
	L2Regularization float64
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
			// Add L2 regularization gradient (lambda * param)
			if opts.L2Regularization > 0 && i > 0 { // don't regularize intercept
				g[i] += opts.L2Regularization * params[i]
			}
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

// Sigmoid applies the logistic sigmoid function element-wise.
func Sigmoid(z float64) float64 {
	// Numerically stable sigmoid
	if z >= 0 {
		return 1.0 / (1.0 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1.0 + e)
}

// Softmax applies the softmax function to a slice of logits.
func Softmax(logits []float64) []float64 {
	maxLogit := logits[0]
	for _, l := range logits[1:] {
		if l > maxLogit {
			maxLogit = l
		}
	}
	var sum float64
	probs := make([]float64, len(logits))
	for i, l := range logits {
		probs[i] = math.Exp(l - maxLogit)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}
