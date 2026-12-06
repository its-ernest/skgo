package pipeline

import (
	"math"
	"testing"

	"github.com/its-ernest/skgo/model"
	"github.com/its-ernest/skgo/transform"
)

func TestPipelineRegressor(t *testing.T) {
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
		{5, 5},
	}
	y := []float64{9, 8, 19, 18, 26}

	p := New(
		model.NewLinearRegression(),
		Step{Name: "scale", Transformer: transform.NewStandardScaler()},
	)

	if err := p.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	pred, err := p.Predict([][]float64{{6, 7}})
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if math.Abs(pred[0]-34) > 1e-3 {
		t.Fatalf("prediction = %v, want ~34", pred[0])
	}
}

func TestPipelineNotFitted(t *testing.T) {
	p := New(model.NewLinearRegression())
	if _, err := p.Predict([][]float64{{1, 2}}); err == nil {
		t.Fatal("expected error before Fit")
	}
}
