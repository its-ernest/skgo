package transform

import "github.com/its-ernest/skgo"

// OneHotEncoder encodes categorical features as a one-hot numeric matrix
// (planned).
type OneHotEncoder struct{}

// NewOneHotEncoder returns an OneHotEncoder stub.
func NewOneHotEncoder() *OneHotEncoder { return &OneHotEncoder{} }

// Fit implements skgo.Transformer.
func (e *OneHotEncoder) Fit(X [][]float64) error { return skgo.ErrNotImplemented }

// Transform implements skgo.Transformer.
func (e *OneHotEncoder) Transform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// FitTransform implements skgo.Transformer.
func (e *OneHotEncoder) FitTransform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// LabelEncoder maps labels to contiguous integers (planned).
type LabelEncoder struct{}

// NewLabelEncoder returns a LabelEncoder stub.
func NewLabelEncoder() *LabelEncoder { return &LabelEncoder{} }

// Fit implements skgo.Transformer.
func (e *LabelEncoder) Fit(X [][]float64) error { return skgo.ErrNotImplemented }

// Transform implements skgo.Transformer.
func (e *LabelEncoder) Transform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// FitTransform implements skgo.Transformer.
func (e *LabelEncoder) FitTransform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}
