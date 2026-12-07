// Command logistic-regression demonstrates binary and multiclass logistic
// regression with probability predictions and regularization.
package main

import (
	"fmt"

	"github.com/its-ernest/skgo/model"
)

func main() {
	fmt.Println("=== Binary Classification ===")
	binaryDemo()

	fmt.Println("\n=== Multiclass Classification ===")
	multiclassDemo()

	fmt.Println("\n=== With L2 Regularization ===")
	regularizedDemo()
}

func binaryDemo() {
	// Suppose we have customer data: [age, income] -> will purchase (1) or not (0)
	X := [][]float64{
		{25, 30}, {30, 40}, {35, 50}, {40, 60}, {45, 70}, // will purchase
		{20, 20}, {22, 25}, {28, 30}, {30, 35}, {32, 38}, // won't purchase
	}
	y := []int{1, 1, 1, 1, 1, 0, 0, 0, 0, 0}

	m := model.NewLogisticRegression(
		model.WithMaxIter(2000),
		model.WithLearningRate(0.1),
	)

	if err := m.Fit(X, y); err != nil {
		panic(err)
	}

	// Predict on new customers
	newCustomers := [][]float64{
		{27, 45}, // likely to purchase
		{24, 22}, // unlikely to purchase
		{40, 65}, // likely to purchase
	}

	predictions, err := m.Predict(newCustomers)
	if err != nil {
		panic(err)
	}

	// Get probability estimates
	probs, err := m.PredictProba(newCustomers)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Predictions: %v\n", predictions)
	fmt.Printf("Probabilities (class 0, class 1):\n")
	for i, p := range probs {
		fmt.Printf("  Customer %d: [%.4f, %.4f] -> class %d\n", i, p[0], p[1], predictions[i])
	}

	// Evaluate on training data
	trainPred, _ := m.Predict(X)
	acc := 0
	for i := range y {
		if trainPred[i] == y[i] {
			acc++
		}
	}
	fmt.Printf("Training accuracy: %.2f%%\n", float64(acc)/float64(len(y))*100)
}

func multiclassDemo() {
	// Suppose we classify iris species by [sepal_length, petal_length]
	X := [][]float64{
		{5.1, 1.4}, {4.9, 1.4}, {4.7, 1.3}, // setosa (0)
		{7.0, 4.7}, {6.4, 4.5}, {6.9, 4.9}, // versicolor (1)
		{6.3, 6.0}, {5.8, 5.1}, {7.1, 5.9}, // virginica (2)
	}
	y := []int{0, 0, 0, 1, 1, 1, 2, 2, 2}

	m := model.NewLogisticRegression(
		model.WithMaxIter(3000),
		model.WithLearningRate(0.1),
	)

	if err := m.Fit(X, y); err != nil {
		panic(err)
	}

	// Predict on new samples
	newSamples := [][]float64{
		{5.0, 1.5}, // likely setosa
		{6.5, 4.6}, // likely versicolor
		{6.5, 5.5}, // likely virginica
	}

	predictions, err := m.Predict(newSamples)
	if err != nil {
		panic(err)
	}

	probs, err := m.PredictProba(newSamples)
	if err != nil {
		panic(err)
	}

	classNames := []string{"setosa", "versicolor", "virginica"}
	fmt.Printf("Predictions: %v\n", predictions)
	fmt.Printf("Probabilities:\n")
	for i, p := range probs {
		fmt.Printf("  Sample %d: ", i)
		for j, prob := range p {
			fmt.Printf("%s=%.4f ", classNames[j], prob)
		}
		fmt.Printf("-> %s\n", classNames[predictions[i]])
	}

	// Evaluate on training data
	trainPred, _ := m.Predict(X)
	acc := 0
	for i := range y {
		if trainPred[i] == y[i] {
			acc++
		}
	}
	fmt.Printf("Training accuracy: %.2f%%\n", float64(acc)/float64(len(y))*100)
}

func regularizedDemo() {
	// High-dimensional data with noise - L2 helps prevent overfitting
	X := [][]float64{
		{1, 2, 0.1, 0.2, 0.3},
		{2, 1, 0.2, 0.1, 0.4},
		{3, 4, 0.3, 0.4, 0.1},
		{4, 3, 0.4, 0.3, 0.2},
	}
	y := []int{0, 0, 1, 1}

	// Without regularization
	m1 := model.NewLogisticRegression(model.WithMaxIter(1000))
	m1.Fit(X, y)
	coef1 := m1.Coef()
	fmt.Printf("Without L2: coef[0] = %.4f\n", coef1[0][0])

	// With L2 regularization
	m2 := model.NewLogisticRegression(
		model.WithMaxIter(1000),
		model.WithL2(1.0),
	)
	m2.Fit(X, y)
	coef2 := m2.Coef()
	fmt.Printf("With L2=1.0: coef[0] = %.4f\n", coef2[0][0])
	fmt.Println("L2 regularization shrinks coefficients towards zero.")
}
