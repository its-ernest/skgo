// Package validation provides input checks shared by the estimator packages.
// Keeping these checks in one place guarantees consistent, predictable errors
// across the library.
package validation

import (
	"fmt"
	"math"

	"github.com/its-ernest/skgo"
)

// Matrix validates a 2D feature matrix. It ensures the matrix is non-empty,
// rectangular (all rows share the same length), and finite.
func Matrix(X [][]float64) error {
	if len(X) == 0 {
		return fmt.Errorf("%w: empty feature matrix", skgo.ErrInvalidInput)
	}
	cols := len(X[0])
	if cols == 0 {
		return fmt.Errorf("%w: feature matrix has zero columns", skgo.ErrInvalidInput)
	}
	for i, row := range X {
		if len(row) != cols {
			return fmt.Errorf("%w: row %d has %d columns, want %d", skgo.ErrInvalidInput, i, len(row), cols)
		}
		for j, v := range row {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("%w: non-finite value at [%d][%d]", skgo.ErrInvalidInput, i, j)
			}
		}
	}
	return nil
}

// Target validates a target vector against a feature matrix. It ensures the
// lengths match and all values are finite.
func Target(X [][]float64, y []float64) error {
	if len(X) != len(y) {
		return fmt.Errorf("%w: %d samples but %d targets", skgo.ErrInvalidInput, len(X), len(y))
	}
	for i, v := range y {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: non-finite target at index %d", skgo.ErrInvalidInput, i)
		}
	}
	return nil
}

// Labels validates integer class labels against a feature matrix.
func Labels(X [][]float64, y []int) error {
	if len(X) != len(y) {
		return fmt.Errorf("%w: %d samples but %d labels", skgo.ErrInvalidInput, len(X), len(y))
	}
	return nil
}

// Rows returns the number of rows in X, or an error if X is empty.
func Rows(X [][]float64) (int, error) {
	if len(X) == 0 {
		return 0, fmt.Errorf("%w: empty feature matrix", skgo.ErrInvalidInput)
	}
	return len(X), nil
}

// Cols returns the number of columns in X, or an error if X is empty.
func Cols(X [][]float64) (int, error) {
	if len(X) == 0 {
		return 0, fmt.Errorf("%w: empty feature matrix", skgo.ErrInvalidInput)
	}
	return len(X[0]), nil
}
