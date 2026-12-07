package model

import (
	"math"
	"testing"
)

func TestLogisticRegressionBinary(t *testing.T) {
	// Simple linearly separable binary data
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
		{5, 5},
	}
	y := []int{0, 0, 1, 1, 1}

	m := NewLogisticRegression(
		WithMaxIter(2000),
		WithLearningRate(0.1),
	)
	if err := m.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	preds, err := m.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	for i := range y {
		if preds[i] != y[i] {
			t.Fatalf("sample %d: pred=%d, true=%d", i, preds[i], y[i])
		}
	}

	// Test PredictProba
	probs, err := m.PredictProba(X)
	if err != nil {
		t.Fatalf("PredictProba: %v", err)
	}
	if len(probs) != len(X) || len(probs[0]) != 2 {
		t.Fatalf("unexpected probs shape: %dx%d", len(probs), len(probs[0]))
	}
	for i := range probs {
		if probs[i][0]+probs[i][1] < 0.99 || probs[i][0]+probs[i][1] > 1.01 {
			t.Fatalf("probs don't sum to 1: %v", probs[i])
		}
	}

	// Test Score
	acc, err := m.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if acc < 1.0 {
		t.Fatalf("accuracy = %.4f, want 1.0", acc)
	}

	// Test Classes
	if len(m.Classes()) != 2 {
		t.Fatalf("expected 2 classes, got %d", len(m.Classes()))
	}
}

func TestLogisticRegressionMulticlass(t *testing.T) {
	// Three classes with distinct regions
	X := [][]float64{
		{1, 1}, {2, 1}, {1, 2}, // class 0
		{5, 5}, {6, 5}, {5, 6}, // class 1
		{9, 1}, {10, 1}, {9, 2}, // class 2
	}
	y := []int{0, 0, 0, 1, 1, 1, 2, 2, 2}

	m := NewLogisticRegression(
		WithMaxIter(3000),
		WithLearningRate(0.1),
	)
	if err := m.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	preds, err := m.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	for i := range y {
		if preds[i] != y[i] {
			t.Fatalf("sample %d: pred=%d, true=%d", i, preds[i], y[i])
		}
	}

	// Test PredictProba - multiclass should have 3 probabilities
	probs, err := m.PredictProba(X)
	if err != nil {
		t.Fatalf("PredictProba: %v", err)
	}
	if len(probs) != len(X) || len(probs[0]) != 3 {
		t.Fatalf("unexpected probs shape: %dx%d", len(probs), len(probs[0]))
	}
	for i := range probs {
		sum := 0.0
		for _, p := range probs[i] {
			sum += p
		}
		if sum < 0.99 || sum > 1.01 {
			t.Fatalf("probs don't sum to 1: %v", probs[i])
		}
	}

	// Test Score
	acc, err := m.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if acc < 1.0 {
		t.Fatalf("accuracy = %.4f, want 1.0", acc)
	}

	// Test Classes
	if len(m.Classes()) != 3 {
		t.Fatalf("expected 3 classes, got %d", len(m.Classes()))
	}
}

func TestLogisticRegressionWithL2(t *testing.T) {
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
	}
	y := []int{0, 0, 1, 1}

	m := NewLogisticRegression(
		WithMaxIter(1000),
		WithL2(1.0),
	)
	if err := m.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	coef := m.Coef()
	for _, row := range coef {
		for _, c := range row {
			if math.Abs(c) > 10 { // L2 should keep coefficients bounded
				t.Fatalf("coefficient unexpectedly large: %v", c)
			}
		}
	}
}

func TestLogisticRegressionNotFitted(t *testing.T) {
	m := NewLogisticRegression()
	if _, err := m.Predict([][]float64{{1, 2}}); err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	if _, err := m.PredictProba([][]float64{{1, 2}}); err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLogisticRegressionInvalidInput(t *testing.T) {
	m := NewLogisticRegression()
	// Ragged matrix
	if err := m.Fit([][]float64{{1, 2}, {3}}, []int{0, 1}); err == nil {
		t.Fatal("expected error for ragged matrix")
	}
	// Negative labels
	if err := m.Fit([][]float64{{1, 2}, {3, 4}}, []int{0, -1}); err == nil {
		t.Fatal("expected error for negative labels")
	}
	// Mismatched lengths
	if err := m.Fit([][]float64{{1, 2}, {3, 4}}, []int{0}); err == nil {
		t.Fatal("expected error for mismatched lengths")
	}
	// Single class
	if err := m.Fit([][]float64{{1, 2}, {3, 4}}, []int{0, 0}); err == nil {
		t.Fatal("expected error for single class")
	}
}
