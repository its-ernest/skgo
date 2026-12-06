package datasets

import "testing"

func TestMakeRegression(t *testing.T) {
	X, y, err := MakeRegression(WithSamples(50), WithFeatures(3), WithSeed(7))
	if err != nil {
		t.Fatalf("MakeRegression: %v", err)
	}
	if len(X) != 50 || len(y) != 50 {
		t.Fatalf("got %d samples, want 50", len(X))
	}
	for _, row := range X {
		if len(row) != 3 {
			t.Fatalf("row has %d features, want 3", len(row))
		}
	}
}

func TestMakeRegressionDeterministic(t *testing.T) {
	X1, y1, _ := MakeRegression(WithSamples(10), WithFeatures(2), WithSeed(3))
	X2, y2, _ := MakeRegression(WithSamples(10), WithFeatures(2), WithSeed(3))
	if X1[0][0] != X2[0][0] || y1[0] != y2[0] {
		t.Fatal("same seed produced different data")
	}
}
