package model

import (
	"math"
	"testing"
)

func TestLinearRegressionFitPredict(t *testing.T) {
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
		{5, 5},
	}
	y := []float64{9, 8, 19, 18, 26}

	m := NewLinearRegression()
	if err := m.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	pred, err := m.Predict([][]float64{{6, 7}})
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if math.Abs(pred[0]-34) > 1e-6 {
		t.Fatalf("prediction = %v, want ~34", pred[0])
	}

	score, err := m.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if score < 0.999 {
		t.Fatalf("R^2 = %v, want ~1", score)
	}
}

func TestLinearRegressionNoIntercept(t *testing.T) {
	X := [][]float64{{1}, {2}, {3}, {4}}
	y := []float64{2, 4, 6, 8}

	m := NewLinearRegression(WithLinearFitIntercept(false))
	if err := m.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	if math.Abs(m.Coef()[0]-2) > 1e-6 {
		t.Fatalf("coef = %v, want 2", m.Coef()[0])
	}
}

func TestLinearRegressionNotFitted(t *testing.T) {
	m := NewLinearRegression()
	if _, err := m.Predict([][]float64{{1, 2}}); err == nil {
		t.Fatal("expected error before Fit")
	}
}

func TestLinearRegressionInvalidInput(t *testing.T) {
	m := NewLinearRegression()
	if err := m.Fit([][]float64{{1, 2}, {3}}, []float64{1, 2}); err == nil {
		t.Fatal("expected error for ragged matrix")
	}
}
