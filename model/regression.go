package model

import (
	"fmt"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/numerical"
	"github.com/its-ernest/skgo/internal/optimization"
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

// WithLinearFitIntercept controls whether an intercept term is fitted. Defaults to
// true. Set to false to force the regression line through the origin.
func WithLinearFitIntercept(v bool) LinearRegressionOption {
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

// --- Logistic Regression ---

// logisticConfig holds the configurable parameters of LogisticRegression.
type logisticConfig struct {
	fitIntercept bool
	maxIter      int
	tol          float64
	l2           float64
	learningRate float64
}

// LogisticRegressionOption configures a LogisticRegression. Constructors accept
// variadic options so hyperparameters can be overridden without changing the
// call signature.
type LogisticRegressionOption = skgo.Option[logisticConfig]

// WithLogisticFitIntercept controls whether an intercept term is fitted. Defaults to
// true. Set to false to force the decision boundary through the origin.
func WithLogisticFitIntercept(v bool) LogisticRegressionOption {
	return func(c *logisticConfig) { c.fitIntercept = v }
}

// WithMaxIter sets the maximum number of gradient descent iterations. Defaults
// to 1000.
func WithMaxIter(v int) LogisticRegressionOption {
	return func(c *logisticConfig) { c.maxIter = v }
}

// WithTol sets the convergence tolerance. Optimization stops when the largest
// parameter update is below this value. Defaults to 1e-4.
func WithTol(v float64) LogisticRegressionOption {
	return func(c *logisticConfig) { c.tol = v }
}

// WithL2 sets the L2 regularization strength (lambda). Defaults to 0 (no
// regularization). Larger values shrink coefficients towards zero.
func WithL2(v float64) LogisticRegressionOption {
	return func(c *logisticConfig) { c.l2 = v }
}

// WithLearningRate sets the gradient descent step size. Defaults to 0.1.
func WithLearningRate(v float64) LogisticRegressionOption {
	return func(c *logisticConfig) { c.learningRate = v }
}

// LogisticRegression fits a logistic regression model for binary or multiclass
// classification using gradient descent with optional L2 regularization.
//
// For binary classification, it learns a single decision boundary using the
// logistic sigmoid. For multiclass, it uses one-vs-rest: one binary classifier
// per class. Probability estimates are available via PredictProba.
//
// Each row of X represents one sample and each column one feature. Targets in y
// are class indices (0, 1, ..., K-1). The number of samples in X must match the
// length of y.
type LogisticRegression struct {
	fitIntercept bool
	maxIter      int
	tol          float64
	l2           float64
	learningRate float64

	classes   []int
	coef      [][]float64 // one row per class (K x features) or single row for binary
	intercept []float64   // one per class
	fitted    bool
}

// NewLogisticRegression returns a LogisticRegression configured with opts.
// Defaults: fitIntercept=true, maxIter=1000, tol=1e-4, L2=0, learningRate=0.1.
func NewLogisticRegression(opts ...LogisticRegressionOption) *LogisticRegression {
	cfg := logisticConfig{
		fitIntercept: true,
		maxIter:      1000,
		tol:          1e-4,
		l2:           0,
		learningRate: 0.1,
	}
	skgo.Apply(&cfg, opts)
	return &LogisticRegression{
		fitIntercept: cfg.fitIntercept,
		maxIter:      cfg.maxIter,
		tol:          cfg.tol,
		l2:           cfg.l2,
		learningRate: cfg.learningRate,
	}
}

// Fit trains the logistic regression model using the provided features X and
// class labels y.
//
// X must be a non-empty rectangular matrix where every row has the same number
// of columns. y must contain one integer class label per sample. Call Fit
// before Predict, PredictProba, or Score.
//
// Returns ErrInvalidInput when X is empty, ragged, or contains non-finite
// values, or when X and y have different lengths, or when y contains negative
// labels.
func (m *LogisticRegression) Fit(X [][]float64, y []int) error {
	if err := validation.Matrix(X); err != nil {
		return err
	}
	if len(X) != len(y) {
		return fmt.Errorf("%w: %d samples but %d labels", skgo.ErrInvalidInput, len(X), len(y))
	}
	for _, v := range y {
		if v < 0 {
			return fmt.Errorf("%w: labels must be non-negative integers", skgo.ErrInvalidInput)
		}
	}

	// Determine unique classes
	classSet := make(map[int]bool)
	for _, v := range y {
		classSet[v] = true
	}
	m.classes = make([]int, 0, len(classSet))
	for c := range classSet {
		m.classes = append(m.classes, c)
	}
	// Sort for deterministic order
	for i := 0; i < len(m.classes); i++ {
		for j := i + 1; j < len(m.classes); j++ {
			if m.classes[i] > m.classes[j] {
				m.classes[i], m.classes[j] = m.classes[j], m.classes[i]
			}
		}
	}

	nSamples := len(X)
	nFeatures := len(X[0])
	nClasses := len(m.classes)

	if nClasses < 2 {
		return fmt.Errorf("%w: need at least 2 classes", skgo.ErrInvalidInput)
	}

	// For binary classification, we only need one set of coefficients
	// For multiclass, we use one-vs-rest: one binary classifier per class
	if nClasses == 2 {
		m.coef = make([][]float64, 1)
		m.intercept = make([]float64, 1)
		// Convert labels to float64 for binary case
		binaryY := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			if y[i] == m.classes[1] {
				binaryY[i] = 1.0
			}
		}
		m.fitBinary(X, binaryY, nSamples, nFeatures, 0)
	} else {
		m.coef = make([][]float64, nClasses)
		m.intercept = make([]float64, nClasses)
		for cIdx, class := range m.classes {
			// Create binary labels: 1 for this class, 0 for others
			binaryY := make([]float64, nSamples)
			for i := 0; i < nSamples; i++ {
				if y[i] == class {
					binaryY[i] = 1.0
				}
			}
			m.fitBinary(X, binaryY, nSamples, nFeatures, cIdx)
		}
	}
	m.fitted = true
	return nil
}

// fitBinary trains a single binary logistic regression using gradient descent.
func (m *LogisticRegression) fitBinary(X [][]float64, y []float64, nSamples, nFeatures, classIdx int) {
	// Initialize coefficients
	nCoef := nFeatures
	if m.fitIntercept {
		nCoef++
	}
	params := make([]float64, nCoef)

	// Gradient descent
	opts := optimization.Options{
		LearningRate:     m.learningRate,
		Iterations:       m.maxIter,
		Tolerance:        m.tol,
		L2Regularization: m.l2,
	}

	// Gradient function for binary logistic regression
	// Loss = -sum(y*log(p) + (1-y)*log(1-p)) + (lambda/2)*||w||^2
	// Gradient w.r.t. w = X^T @ (p - y) + lambda * w
	// Gradient w.r.t. intercept = sum(p - y)
	grad := func(params []float64) []float64 {
		grad := make([]float64, len(params))
		for i := 0; i < nSamples; i++ {
			// Compute linear predictor
			z := 0.0
			offset := 0
			if m.fitIntercept {
				z += params[0]
				offset = 1
			}
			for j := 0; j < nFeatures; j++ {
				z += params[offset+j] * X[i][j]
			}
			p := optimization.Sigmoid(z)
			diff := p - y[i]
			if m.fitIntercept {
				grad[0] += diff
			}
			for j := 0; j < nFeatures; j++ {
				grad[offset+j] += diff * X[i][j]
			}
		}
		// Average gradients
		invN := 1.0 / float64(nSamples)
		for k := range grad {
			grad[k] *= invN
		}
		return grad
	}

	optimization.BatchGradientDescent(params, grad, opts)

	// Store coefficients
	if m.fitIntercept {
		m.intercept[classIdx] = params[0]
		m.coef[classIdx] = params[1:]
	} else {
		m.intercept[classIdx] = 0
		m.coef[classIdx] = params
	}
}

// Predict returns the predicted class label for each row of X.
//
// The model must be fitted with Fit before calling Predict. X must have the
// same number of features the model was trained on.
//
// Returns ErrNotFitted if the model has not been fitted, or ErrInvalidInput
// when X is malformed or has the wrong number of features.
func (m *LogisticRegression) Predict(X [][]float64) ([]int, error) {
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
	if n != len(m.coef[0]) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(m.coef[0]), n)
	}

	preds := make([]int, len(X))
	for i, row := range X {
		preds[i] = m.predictRow(row)
	}
	return preds, nil
}

// predictRow returns the predicted class for a single row.
func (m *LogisticRegression) predictRow(row []float64) int {
	if len(m.classes) == 2 {
		// Binary: use the single binary classifier
		z := m.intercept[0]
		for j, x := range row {
			z += m.coef[0][j] * x
		}
		p := optimization.Sigmoid(z)
		if p >= 0.5 {
			return m.classes[1]
		}
		return m.classes[0]
	}
	// Multiclass one-vs-rest: pick class with highest probability
	bestClass := m.classes[0]
	bestProb := -1.0
	for cIdx := range m.classes {
		z := m.intercept[cIdx]
		for j, x := range row {
			z += m.coef[cIdx][j] * x
		}
		p := optimization.Sigmoid(z)
		if p > bestProb {
			bestProb = p
			bestClass = m.classes[cIdx]
		}
	}
	return bestClass
}

// PredictProba returns the predicted class probabilities for each row of X.
//
// For binary classification, returns a slice of length 2 per sample with
// probabilities for class 0 and class 1. For multiclass, returns a slice of
// length K per sample with probabilities for each class (summing to 1).
//
// The model must be fitted with Fit before calling PredictProba.
//
// Returns ErrNotFitted if the model has not been fitted, or ErrInvalidInput
// when X is malformed or has the wrong number of features.
func (m *LogisticRegression) PredictProba(X [][]float64) ([][]float64, error) {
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
	if n != len(m.coef[0]) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(m.coef[0]), n)
	}

	probs := make([][]float64, len(X))
	for i, row := range X {
		if len(m.classes) == 2 {
			z := m.intercept[0]
			for j, x := range row {
				z += m.coef[0][j] * x
			}
			p1 := optimization.Sigmoid(z)
			probs[i] = []float64{1 - p1, p1}
		} else {
			logits := make([]float64, len(m.classes))
			for cIdx := range m.classes {
				z := m.intercept[cIdx]
				for j, x := range row {
					z += m.coef[cIdx][j] * x
				}
				logits[cIdx] = z
			}
			probs[i] = optimization.Softmax(logits)
		}
	}
	return probs, nil
}

// Score returns the mean accuracy of the predictions on X relative to y.
//
// The model must be fitted with Fit before calling Score.
//
// Returns ErrNotFitted if the model has not been fitted, or an error when X
// and y are malformed or have mismatched lengths.
func (m *LogisticRegression) Score(X [][]float64, y []int) (float64, error) {
	if !m.fitted {
		return 0, skgo.ErrNotFitted
	}
	if err := validation.Matrix(X); err != nil {
		return 0, err
	}
	if len(X) != len(y) {
		return 0, fmt.Errorf("%w: %d samples but %d labels", skgo.ErrInvalidInput, len(X), len(y))
	}

	preds, err := m.Predict(X)
	if err != nil {
		return 0, err
	}
	correct := 0
	for i := range y {
		if preds[i] == y[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(y)), nil
}

// Classes returns the sorted unique class labels seen during training.
func (m *LogisticRegression) Classes() []int {
	out := make([]int, len(m.classes))
	copy(out, m.classes)
	return out
}

// Coef returns a copy of the fitted coefficients. For binary classification,
// returns one row. For multiclass, returns one row per class.
func (m *LogisticRegression) Coef() [][]float64 {
	out := make([][]float64, len(m.coef))
	for i := range m.coef {
		out[i] = make([]float64, len(m.coef[i]))
		copy(out[i], m.coef[i])
	}
	return out
}

// Intercept returns a copy of the fitted intercepts. One per class.
func (m *LogisticRegression) Intercept() []float64 {
	out := make([]float64, len(m.intercept))
	copy(out, m.intercept)
	return out
}
