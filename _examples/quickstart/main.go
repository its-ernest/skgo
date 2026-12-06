// Command quickstart mirrors the README quick start: fit a linear regression
// and print predictions.
package main

import (
	"fmt"

	"github.com/its-ernest/skgo/model"
)

func main() {
	X := [][]float64{
		{1, 2},
		{2, 1},
		{3, 4},
		{4, 3},
		{5, 5},
	}
	y := []float64{9, 8, 19, 18, 26}

	m := model.NewLinearRegression()

	if err := m.Fit(X, y); err != nil {
		panic(err)
	}

	predictions, err := m.Predict([][]float64{
		{6, 7},
	})
	if err != nil {
		panic(err)
	}

	fmt.Println(predictions)
}
