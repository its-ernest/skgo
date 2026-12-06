package transform

import (
	"math"
	"testing"
)

func TestStandardScaler(t *testing.T) {
	X := [][]float64{{1, 10}, {2, 20}, {3, 30}}
	s := NewStandardScaler()
	out, err := s.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	for j := 0; j < 2; j++ {
		var mean float64
		for i := range out {
			mean += out[i][j]
		}
		mean /= float64(len(out))
		if math.Abs(mean) > 1e-9 {
			t.Fatalf("column %d mean = %v, want 0", j, mean)
		}
	}
}

func TestMinMaxScaler(t *testing.T) {
	X := [][]float64{{1, 10}, {2, 20}, {3, 30}}
	s := NewMinMaxScaler()
	out, err := s.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	if math.Abs(out[0][0]-0) > 1e-9 || math.Abs(out[2][0]-1) > 1e-9 {
		t.Fatalf("unexpected scaled range: %v .. %v", out[0][0], out[2][0])
	}
}

func TestScalerNotFitted(t *testing.T) {
	s := NewStandardScaler()
	if _, err := s.Transform([][]float64{{1}}); err == nil {
		t.Fatal("expected error before Fit")
	}
}
