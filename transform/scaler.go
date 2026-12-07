package transform

import (
	"fmt"
	"math"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/validation"
)

// StandardScaler standardizes features by removing the mean and scaling to unit
// variance.
//
// For each feature (column), Fit computes the mean and standard deviation, and
// Transform replaces each value x with (x - mean) / scale. Use StandardScaler
// when features have different scales and you want each to contribute
// comparably to a model.
//
// Call Fit before Transform or FitTransform. Each row of X represents one
// sample and each column one feature.
type StandardScaler struct {
	mean   []float64
	scale  []float64
	fitted bool
}

// NewStandardScaler returns a StandardScaler ready to be fitted with Fit.
func NewStandardScaler() *StandardScaler { return &StandardScaler{} }

// Fit computes the per-feature mean and standard deviation from X.
//
// X must be a non-empty rectangular matrix. Features with zero variance are
// scaled by 1 so they are not divided by zero.
//
// Returns ErrInvalidInput when X is empty, ragged, or contains non-finite
// values.
func (s *StandardScaler) Fit(X [][]float64) error {
	if err := validation.Matrix(X); err != nil {
		return err
	}
	rows, cols := len(X), len(X[0])
	s.mean = make([]float64, cols)
	s.scale = make([]float64, cols)
	for j := 0; j < cols; j++ {
		var sum float64
		for i := 0; i < rows; i++ {
			sum += X[i][j]
		}
		mean := sum / float64(rows)
		var sq float64
		for i := 0; i < rows; i++ {
			d := X[i][j] - mean
			sq += d * d
		}
		std := math.Sqrt(sq / float64(rows))
		if std == 0 {
			std = 1
		}
		s.mean[j] = mean
		s.scale[j] = std
	}
	s.fitted = true
	return nil
}

// Transform applies (x - mean) / scale to every feature of every row of X.
//
// The scaler must be fitted with Fit before calling Transform. X must have the
// same number of features the scaler was fitted on.
//
// Returns ErrNotFitted if the scaler has not been fitted, or ErrInvalidInput
// when X is malformed or has the wrong number of features.
func (s *StandardScaler) Transform(X [][]float64) ([][]float64, error) {
	if !s.fitted {
		return nil, skgo.ErrNotFitted
	}
	if err := validation.Matrix(X); err != nil {
		return nil, err
	}
	cols, err := validation.Cols(X)
	if err != nil {
		return nil, err
	}
	if cols != len(s.mean) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(s.mean), cols)
	}
	out := make([][]float64, len(X))
	for i, row := range X {
		out[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			out[i][j] = (row[j] - s.mean[j]) / s.scale[j]
		}
	}
	return out, nil
}

// FitTransform fits the scaler on X and transforms X in a single call.
//
// It is equivalent to calling Fit followed by Transform. Returns an error if
// X is malformed.
func (s *StandardScaler) FitTransform(X [][]float64) ([][]float64, error) {
	if err := s.Fit(X); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// MinMaxScaler scales features to the [0, 1] range.
//
// For each feature, Fit computes the minimum and maximum, and Transform
// replaces each value x with (x - min) / (max - min). Use MinMaxScaler when
// you need bounded feature values, for example when feeding data into a
// distance-based model.
//
// Call Fit before Transform or FitTransform. Each row of X represents one
// sample and each column one feature.
type MinMaxScaler struct {
	min    []float64
	max    []float64
	fitted bool
}

// NewMinMaxScaler returns a MinMaxScaler ready to be fitted with Fit.
func NewMinMaxScaler() *MinMaxScaler { return &MinMaxScaler{} }

// Fit computes the per-feature minimum and maximum from X.
//
// X must be a non-empty rectangular matrix. Constant features (min == max) are
// scaled to a width of 1 so they are not divided by zero.
//
// Returns ErrInvalidInput when X is empty, ragged, or contains non-finite
// values.
func (s *MinMaxScaler) Fit(X [][]float64) error {
	if err := validation.Matrix(X); err != nil {
		return err
	}
	rows, cols := len(X), len(X[0])
	s.min = make([]float64, cols)
	s.max = make([]float64, cols)
	for j := 0; j < cols; j++ {
		lo, hi := X[0][j], X[0][j]
		for i := 1; i < rows; i++ {
			if X[i][j] < lo {
				lo = X[i][j]
			}
			if X[i][j] > hi {
				hi = X[i][j]
			}
		}
		if hi == lo {
			hi = lo + 1
		}
		s.min[j] = lo
		s.max[j] = hi
	}
	s.fitted = true
	return nil
}

// Transform applies (x - min) / (max - min) to every feature of every row of X.
//
// The scaler must be fitted with Fit before calling Transform. X must have the
// same number of features the scaler was fitted on.
//
// Returns ErrNotFitted if the scaler has not been fitted, or ErrInvalidInput
// when X is malformed or has the wrong number of features.
func (s *MinMaxScaler) Transform(X [][]float64) ([][]float64, error) {
	if !s.fitted {
		return nil, skgo.ErrNotFitted
	}
	if err := validation.Matrix(X); err != nil {
		return nil, err
	}
	cols, err := validation.Cols(X)
	if err != nil {
		return nil, err
	}
	if cols != len(s.min) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(s.min), cols)
	}
	out := make([][]float64, len(X))
	for i, row := range X {
		out[i] = make([]float64, cols)
		for j := 0; j < cols; j++ {
			out[i][j] = (row[j] - s.min[j]) / (s.max[j] - s.min[j])
		}
	}
	return out, nil
}

// FitTransform fits the scaler on X and transforms X in a single call.
//
// It is equivalent to calling Fit followed by Transform. Returns an error if
// X is malformed.
func (s *MinMaxScaler) FitTransform(X [][]float64) ([][]float64, error) {
	if err := s.Fit(X); err != nil {
		return nil, err
	}
	return s.Transform(X)
}
