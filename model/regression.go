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

// LinearRegressionOption configures a LinearRegression. Constructors accept
// variadic options so hyperparameters can be overridden without changing the
// call signature.
type LinearRegressionOption = skgo.Option[linearConfig]

// WithFitIntercept controls whether an intercept term is fitted. Defaults to
// true. Set to false to force the regression line through the origin.
func WithFitIntercept(v bool) LinearRegressionOption {
	return func(c *linearConfig) { c.fitIntercept = v }
}

// LinearRegression fits a linear model with coefficients and an intercept that
// minimize the residual sum of squares between the predictions and the target.
//
// It learns a linear relationship between input features and a continuous
// target value. Use it when you expect the target to change linearly with the
// features, for example predicting house prices from square footage.
//
// Each row of X represents one sample and each column one feature. The number
// of samples in X must match the length of y.
type LinearRegression struct {
	fitIntercept bool

	coef      []float64
	intercept float64
	fitted    bool
}

// NewLinearRegression returns a LinearRegression configured with opts. When no
// options are provided, an intercept term is fitted.
func NewLinearRegression(opts ...LinearRegressionOption) *LinearRegression {
	cfg := linearConfig{fitIntercept: true}
	skgo.Apply(&cfg, opts)
	return &LinearRegression{fitIntercept: cfg.fitIntercept}
}

// Fit trains the linear regression model using the provided features X and
// target values y.
//
// X must be a non-empty rectangular matrix where every row has the same number
// of columns. y must contain one target value per sample. Call Fit before
// Predict or Score.
//
// Returns ErrInvalidInput when X is empty, ragged, or contains non-finite
// values, or when X and y have different lengths.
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

// Predict returns the predicted target for each row of X, one prediction per
// row.
//
// The model must be fitted with Fit before calling Predict. X must have the
// same number of features the model was trained on.
//
// Returns ErrNotFitted if the model has not been fitted, or ErrInvalidInput
// when X is malformed or has the wrong number of features.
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

// Score returns the coefficient of determination R^2 of the predictions on X
// relative to y.
//
// R^2 measures how well the predictions explain the variance in y. A value of
// 1 means perfect predictions; a value of 0 means the model performs no better
// than predicting the mean of y.
//
// Returns ErrNotFitted if the model has not been fitted, or an error when X
// and y are malformed or y has zero total variance.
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

// Coef returns a copy of the fitted coefficients, one per feature. The
// coefficients are only valid after a successful call to Fit.
func (m *LinearRegression) Coef() []float64 {
	out := make([]float64, len(m.coef))
	copy(out, m.coef)
	return out
}

// Intercept returns the fitted intercept term. The intercept is only valid
// after a successful call to Fit when fitIntercept is enabled; otherwise it is
// zero.
func (m *LinearRegression) Intercept() float64 { return m.intercept }
