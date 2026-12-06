package model

import (
	"fmt"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/numerical"
	"github.com/its-ernest/skgo/internal/validation"
)

// linearConfig holds the configurable parameters of LinearRegression.
type linearConfig struct {
	fitIntercept bool
}

// LinearRegressionOption configures a LinearRegression.
type LinearRegressionOption = skgo.Option[linearConfig]

// WithFitIntercept controls whether an intercept term is fitted. Defaults to true.
func WithFitIntercept(v bool) LinearRegressionOption {
	return func(c *linearConfig) { c.fitIntercept = v }
}

// LinearRegression fits a linear model with coefficients w and intercept b
// minimizing the residual sum of squares.
type LinearRegression struct {
	fitIntercept bool

	coef      []float64
	intercept float64
	fitted    bool
}

// NewLinearRegression returns a LinearRegression configured with opts.
func NewLinearRegression(opts ...LinearRegressionOption) *LinearRegression {
	cfg := linearConfig{fitIntercept: true}
	skgo.Apply(&cfg, opts)
	return &LinearRegression{fitIntercept: cfg.fitIntercept}
}

// Fit solves the ordinary least-squares problem for (X, y).
func (m *LinearRegression) Fit(X [][]float64, y []float64) error {
	if err := validation.Matrix(X); err != nil {
		return err
	}
	if err := validation.Target(X, y); err != nil {
		return err
	}

	mat, err := numerical.FromRows(X)
	if err != nil {
		return err
	}
	if m.fitIntercept {
		mat = numerical.WithIntercept(mat)
	}

	coef, err := numerical.LeastSquares(mat, y)
	if err != nil {
		return err
	}

	if m.fitIntercept {
		m.intercept = coef[0]
		m.coef = coef[1:]
	} else {
		m.intercept = 0
		m.coef = coef
	}
	m.fitted = true
	return nil
}

// Predict returns the predicted target for each row of X.
func (m *LinearRegression) Predict(X [][]float64) ([]float64, error) {
	if !m.fitted {
		return nil, skgo.ErrNotFitted
	}
	if err := validation.Matrix(X); err != nil {
		return nil, err
	}
	n, err := validation.Cols(X)
	if err != nil {
		return nil, err
	}
	if n != len(m.coef) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(m.coef), n)
	}

	out := make([]float64, len(X))
	for i, row := range X {
		dot, err := numerical.Dot(row, m.coef)
		if err != nil {
			return nil, err
		}
		out[i] = m.intercept + dot
	}
	return out, nil
}

// Score returns the coefficient of determination R^2 of the predictions.
func (m *LinearRegression) Score(X [][]float64, y []float64) (float64, error) {
	pred, err := m.Predict(X)
	if err != nil {
		return 0, err
	}
	if err := validation.Target(X, y); err != nil {
		return 0, err
	}

	var mean float64
	for _, v := range y {
		mean += v
	}
	mean /= float64(len(y))

	var ssRes, ssTot float64
	for i := range y {
		d := y[i] - pred[i]
		ssRes += d * d
		t := y[i] - mean
		ssTot += t * t
	}
	if ssTot == 0 {
		return 0, fmt.Errorf("%w: zero total variance", skgo.ErrInvalidInput)
	}
	return 1 - ssRes/ssTot, nil
}

// Coef returns a copy of the fitted coefficients.
func (m *LinearRegression) Coef() []float64 {
	out := make([]float64, len(m.coef))
	copy(out, m.coef)
	return out
}

// Intercept returns the fitted intercept.
func (m *LinearRegression) Intercept() float64 { return m.intercept }
