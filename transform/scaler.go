package transform

import (
	"fmt"
	"math"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/validation"
)

// StandardScaler standardizes features by removing the mean and scaling to unit
// variance.
type StandardScaler struct {
	mean   []float64
	scale  []float64
	fitted bool
}

// NewStandardScaler returns a StandardScaler.
func NewStandardScaler() *StandardScaler { return &StandardScaler{} }

// Fit computes the per-feature mean and standard deviation.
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

// Transform applies (x - mean) / scale to every row.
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

// FitTransform fits the scaler and transforms X in one call.
func (s *StandardScaler) FitTransform(X [][]float64) ([][]float64, error) {
	if err := s.Fit(X); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// MinMaxScaler scales features to the [0, 1] range.
type MinMaxScaler struct {
	min    []float64
	max    []float64
	fitted bool
}

// NewMinMaxScaler returns a MinMaxScaler.
func NewMinMaxScaler() *MinMaxScaler { return &MinMaxScaler{} }

// Fit computes the per-feature minimum and maximum.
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

// Transform applies (x - min) / (max - min) to every row.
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

// FitTransform fits the scaler and transforms X in one call.
func (s *MinMaxScaler) FitTransform(X [][]float64) ([][]float64, error) {
	if err := s.Fit(X); err != nil {
		return nil, err
	}
	return s.Transform(X)
}
