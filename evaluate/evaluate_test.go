package evaluate

import (
	"math"
	"testing"
)

func TestRegressionMetrics(t *testing.T) {
	yTrue := []float64{1, 2, 3, 4}
	yPred := []float64{1, 2, 3, 5}

	mse, err := MeanSquaredError(yTrue, yPred)
	if err != nil {
		t.Fatalf("MSE: %v", err)
	}
	if math.Abs(mse-0.25) > 1e-9 {
		t.Fatalf("MSE = %v, want 0.25", mse)
	}

	r2, err := R2(yTrue, yPred)
	if err != nil {
		t.Fatalf("R2: %v", err)
	}
	if math.Abs(r2-0.8) > 1e-9 {
		t.Fatalf("R2 = %v, want 0.8", r2)
	}
}

func TestAccuracyAndConfusion(t *testing.T) {
	yTrue := []int{0, 1, 1, 0, 1}
	yPred := []int{0, 1, 0, 0, 1}

	acc, err := Accuracy(yTrue, yPred)
	if err != nil {
		t.Fatalf("Accuracy: %v", err)
	}
	if math.Abs(acc-0.8) > 1e-9 {
		t.Fatalf("accuracy = %v, want 0.8", acc)
	}

	cm, labels, err := ConfusionMatrix(yTrue, yPred)
	if err != nil {
		t.Fatalf("ConfusionMatrix: %v", err)
	}
	if len(labels) != 2 || cm[0][0] != 2 || cm[1][1] != 2 || cm[1][0] != 1 {
		t.Fatalf("unexpected confusion matrix: %v labels=%v", cm, labels)
	}
}

func TestTrainTestSplit(t *testing.T) {
	X := [][]float64{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}}
	y := []float64{1, 2, 3, 4, 5, 6, 7, 8}

	XTrain, XTest, yTrain, yTest, err := TrainTestSplit(X, y, WithTestSize(0.25), WithSeed(1))
	if err != nil {
		t.Fatalf("TrainTestSplit: %v", err)
	}
	if len(XTest) != 2 || len(yTest) != 2 {
		t.Fatalf("test size = %d, want 2", len(XTest))
	}
	if len(XTrain) != 6 || len(yTrain) != 6 {
		t.Fatalf("train size = %d, want 6", len(XTrain))
	}
}

func TestKFold(t *testing.T) {
	folds, err := KFold(10, 5, 0)
	if err != nil {
		t.Fatalf("KFold: %v", err)
	}
	if len(folds) != 5 {
		t.Fatalf("folds = %d, want 5", len(folds))
	}
	seen := make(map[int]bool)
	for _, f := range folds {
		for _, idx := range f {
			if seen[idx] {
				t.Fatalf("index %d appears twice", idx)
			}
			seen[idx] = true
		}
	}
	if len(seen) != 10 {
		t.Fatalf("covered %d indices, want 10", len(seen))
	}
}
