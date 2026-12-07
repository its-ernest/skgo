// Command quickstart mirrors the README quick start: fit a linear regression,
// predict a target, and print evaluation metrics.
package main

import (
	"fmt"

	"github.com/its-ernest/skgo/evaluate"
	"github.com/its-ernest/skgo/model"
)

func main() {
	// One row per sample, one column per feature.
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
		{5, 5},
	}

	// One target per sample.
	y := []float64{9, 8, 19, 18, 26}

	m := model.NewLinearRegression()
	if err := m.Fit(X, y); err != nil {
		panic(err)
	}

	// Predict on new samples.
	predictions, err := m.Predict([][]float64{{6, 7}})
	if err != nil {
		panic(err)
	}
	fmt.Printf("predictions: %v\n", predictions)

	// Evaluate on the training data.
	trainPred, err := m.Predict(X)
	if err != nil {
		panic(err)
	}

	r2, err := evaluate.R2(y, trainPred)
	if err != nil {
		panic(err)
	}
	mse, err := evaluate.MeanSquaredError(y, trainPred)
	if err != nil {
		panic(err)
	}

	fmt.Printf("R²  = %.4f\n", r2)
	fmt.Printf("MSE = %.4f\n", mse)
}
