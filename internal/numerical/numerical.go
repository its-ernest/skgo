// Package numerical wraps the Gonum linear-algebra primitives used by the
// estimator packages. Gonum is an implementation dependency only: nothing in
// this package is part of the public API surface of skgo.
package numerical

import (
	"fmt"

	"gonum.org/v1/gonum/mat"
)

// Dense is a re-exported alias so internal callers do not import Gonum directly.
type Dense = mat.Dense

// FromRows converts a slice of rows into a column-major Dense matrix.
func FromRows(X [][]float64) (*Dense, error) {
	if len(X) == 0 {
		return nil, fmt.Errorf("numerical: empty matrix")
	}
	rows := len(X)
	cols := len(X[0])
	m := mat.NewDense(rows, cols, nil)
	for i, row := range X {
		if len(row) != cols {
			return nil, fmt.Errorf("numerical: ragged matrix at row %d", i)
		}
		m.SetRow(i, row)
	}
	return m, nil
}

// WithIntercept returns a copy of X with a leading column of ones, used to
// model an intercept term.
func WithIntercept(X *Dense) *Dense {
	rows, cols := X.Dims()
	out := mat.NewDense(rows, cols+1, nil)
	for i := 0; i < rows; i++ {
		out.Set(i, 0, 1)
		for j := 0; j < cols; j++ {
			out.Set(i, j+1, X.At(i, j))
		}
	}
	return out
}

// LeastSquares solves the ordinary least-squares problem min ||Xb - y|| using a
// QR decomposition. X is expected to already include an intercept column when
// one is desired.
func LeastSquares(X *Dense, y []float64) ([]float64, error) {
	rows, cols := X.Dims()
	if len(y) != rows {
		return nil, fmt.Errorf("numerical: %d rows but %d targets", rows, len(y))
	}
	b := mat.NewVecDense(rows, y)
	var qr mat.QR
	qr.Factorize(X)
	coef := mat.NewVecDense(cols, nil)
	if err := qr.SolveVecTo(coef, false, b); err != nil {
		return nil, fmt.Errorf("numerical: least squares solve: %w", err)
	}
	return coef.RawVector().Data, nil
}

// Dot computes the dot product of a and b.
func Dot(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("numerical: length mismatch %d != %d", len(a), len(b))
	}
	var sum float64
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum, nil
}
