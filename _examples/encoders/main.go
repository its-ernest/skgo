// Command encoders demonstrates OneHotEncoder for categorical features and
// LabelEncoder for target labels.
package main

import (
	"fmt"

	"github.com/its-ernest/skgo/transform"
)

func main() {
	fmt.Println("=== OneHotEncoder ===")
	oneHotDemo()

	fmt.Println("\n=== LabelEncoder ===")
	labelEncoderDemo()

	fmt.Println("\n=== Pipeline with OneHotEncoder ===")
	pipelineDemo()
}

func oneHotDemo() {
	// Categorical features: [color, size]
	X := [][]string{
		{"red", "small"},
		{"blue", "large"},
		{"green", "medium"},
		{"red", "large"},
		{"blue", "small"},
	}

	enc := transform.NewOneHotEncoder()
	encoded, err := enc.FitTransform(X)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Input (%d samples, %d features):\n", len(X), len(X[0]))
	for _, row := range X {
		fmt.Printf("  %v\n", row)
	}

	fmt.Printf("\nEncoded (%d samples, %d features):\n", len(encoded), len(encoded[0]))
	for _, row := range encoded {
		fmt.Printf("  %v\n", row)
	}

	fmt.Printf("\nCategories per feature:\n")
	for j, cats := range enc.Categories() {
		fmt.Printf("  Feature %d: %v\n", j, cats)
	}

	// Transform new data (including unknown category)
	newData := [][]string{
		{"green", "small"},
		{"yellow", "medium"}, // "yellow" unknown
	}
	newEncoded, err := enc.Transform(newData)
	if err != nil {
		panic(err)
	}
	fmt.Printf("\nNew data with unknown category 'yellow':\n")
	for i, row := range newEncoded {
		fmt.Printf("  %v -> %v\n", newData[i], row)
	}
}

func labelEncoderDemo() {
	// String labels
	y := []string{"spam", "ham", "spam", "ham", "spam", "spam"}

	enc := transform.NewLabelEncoder()
	encoded, err := enc.FitTransform(y)
	if err != nil {
		panic(err)
	}

	fmt.Printf("Original labels: %v\n", y)
	fmt.Printf("Encoded:         %v\n", encoded)
	fmt.Printf("Classes:         %v\n", enc.Classes())

	// Inverse transform
	decoded, err := enc.InverseTransform(encoded)
	if err != nil {
		panic(err)
	}
	fmt.Printf("Decoded:         %v\n", decoded)

	// Use with a classifier - encode labels before training, decode predictions
	// after predicting
	fmt.Println("\n--- Simulating classifier workflow ---")
	trainLabels := []string{"cat", "dog", "bird", "cat", "dog"}

	labelEnc := transform.NewLabelEncoder()
	trainEncoded, _ := labelEnc.FitTransform(trainLabels)
	fmt.Printf("Train encoded: %v\n", trainEncoded)

	// Simulate classifier predictions (indices)
	predIndices := []int{0, 1, 2} // bird, cat, dog
	predLabels, _ := labelEnc.InverseTransform(predIndices)
	fmt.Printf("Predicted labels: %v\n", predLabels)
}

func pipelineDemo() {
	// Note: Pipeline currently works with [][]float64 transformers.
	// OneHotEncoder works with [][]string. In a full implementation,
	// you would use OneHotEncoder before the pipeline, then pass the
	// encoded [][]float64 to the pipeline.
	//
	// This demo shows the concept:
	fmt.Println("OneHotEncoder produces [][]float64 compatible with Pipeline:")
	X := [][]string{
		{"red", "small"},
		{"blue", "large"},
		{"green", "medium"},
	}
	enc := transform.NewOneHotEncoder()
	encoded, _ := enc.FitTransform(X)
	fmt.Printf("Encoded shape: %d x %d\n", len(encoded), len(encoded[0]))
	fmt.Printf("First row: %v\n", encoded[0])
	fmt.Println("This can be fed directly into a Pipeline with a scaler + estimator.")
}
