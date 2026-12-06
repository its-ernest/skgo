package evaluate

import (
	"fmt"
	"math"

	"github.com/its-ernest/skgo"
)

// MeanSquaredError returns the average squared difference between yTrue and yPred.
func MeanSquaredError(yTrue, yPred []float64) (float64, error) {
	if err := checkRegression(yTrue, yPred); err != nil {
		return 0, err
	}
	var sum float64
	for i := range yTrue {
		d := yTrue[i] - yPred[i]
		sum += d * d
	}
	return sum / float64(len(yTrue)), nil
}

// RootMeanSquaredError returns the square root of the MSE.
func RootMeanSquaredError(yTrue, yPred []float64) (float64, error) {
	mse, err := MeanSquaredError(yTrue, yPred)
	if err != nil {
		return 0, err
	}
	return math.Sqrt(mse), nil
}

// MeanAbsoluteError returns the average absolute difference.
func MeanAbsoluteError(yTrue, yPred []float64) (float64, error) {
	if err := checkRegression(yTrue, yPred); err != nil {
		return 0, err
	}
	var sum float64
	for i := range yTrue {
		sum += math.Abs(yTrue[i] - yPred[i])
	}
	return sum / float64(len(yTrue)), nil
}

// R2 returns the coefficient of determination.
func R2(yTrue, yPred []float64) (float64, error) {
	if err := checkRegression(yTrue, yPred); err != nil {
		return 0, err
	}
	var mean float64
	for _, v := range yTrue {
		mean += v
	}
	mean /= float64(len(yTrue))

	var ssRes, ssTot float64
	for i := range yTrue {
		d := yTrue[i] - yPred[i]
		ssRes += d * d
		t := yTrue[i] - mean
		ssTot += t * t
	}
	if ssTot == 0 {
		return 0, fmt.Errorf("%w: zero total variance", skgo.ErrInvalidInput)
	}
	return 1 - ssRes/ssTot, nil
}

// Accuracy returns the fraction of correct predictions.
func Accuracy(yTrue, yPred []int) (float64, error) {
	if len(yTrue) != len(yPred) {
		return 0, fmt.Errorf("%w: %d labels but %d predictions", skgo.ErrInvalidInput, len(yTrue), len(yPred))
	}
	if len(yTrue) == 0 {
		return 0, fmt.Errorf("%w: empty labels", skgo.ErrInvalidInput)
	}
	var correct int
	for i := range yTrue {
		if yTrue[i] == yPred[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(yTrue)), nil
}

// ConfusionMatrix returns a square matrix where entry [i][j] counts samples of
// true class i predicted as class j. Labels are the sorted unique values present.
func ConfusionMatrix(yTrue, yPred []int) ([][]int, []int, error) {
	if len(yTrue) != len(yPred) {
		return nil, nil, fmt.Errorf("%w: %d labels but %d predictions", skgo.ErrInvalidInput, len(yTrue), len(yPred))
	}
	labels, index := uniqueSorted(yTrue, yPred)
	n := len(labels)
	cm := make([][]int, n)
	for i := range cm {
		cm[i] = make([]int, n)
	}
	for i := range yTrue {
		cm[index[yTrue[i]]][index[yPred[i]]]++
	}
	return cm, labels, nil
}

// Precision, Recall, and F1 return macro-averaged scores over the labels present.
func Precision(yTrue, yPred []int) (float64, error) { return prf(yTrue, yPred, 0) }
func Recall(yTrue, yPred []int) (float64, error)    { return prf(yTrue, yPred, 1) }
func F1(yTrue, yPred []int) (float64, error)        { return prf(yTrue, yPred, 2) }

func prf(yTrue, yPred []int, which int) (float64, error) {
	cm, labels, err := ConfusionMatrix(yTrue, yPred)
	if err != nil {
		return 0, err
	}
	var total float64
	for c := range labels {
		tp := float64(cm[c][c])
		var fp, fn float64
		for j := range labels {
			if j != c {
				fp += float64(cm[j][c])
				fn += float64(cm[c][j])
			}
		}
		switch which {
		case 0: // precision
			if tp+fp > 0 {
				total += tp / (tp + fp)
			}
		case 1: // recall
			if tp+fn > 0 {
				total += tp / (tp + fn)
			}
		case 2: // f1
			p, r := 0.0, 0.0
			if tp+fp > 0 {
				p = tp / (tp + fp)
			}
			if tp+fn > 0 {
				r = tp / (tp + fn)
			}
			if p+r > 0 {
				total += 2 * p * r / (p + r)
			}
		}
	}
	return total / float64(len(labels)), nil
}

func checkRegression(yTrue, yPred []float64) error {
	if len(yTrue) != len(yPred) {
		return fmt.Errorf("%w: %d targets but %d predictions", skgo.ErrInvalidInput, len(yTrue), len(yPred))
	}
	if len(yTrue) == 0 {
		return fmt.Errorf("%w: empty targets", skgo.ErrInvalidInput)
	}
	return nil
}

func uniqueSorted(a, b []int) ([]int, map[int]int) {
	seen := make(map[int]struct{})
	for _, v := range a {
		seen[v] = struct{}{}
	}
	for _, v := range b {
		seen[v] = struct{}{}
	}
	labels := make([]int, 0, len(seen))
	for v := range seen {
		labels = append(labels, v)
	}
	// insertion sort keeps this dependency-free and deterministic
	for i := 1; i < len(labels); i++ {
		for j := i; j > 0 && labels[j-1] > labels[j]; j-- {
			labels[j-1], labels[j] = labels[j], labels[j-1]
		}
	}
	index := make(map[int]int, len(labels))
	for i, v := range labels {
		index[v] = i
	}
	return labels, index
}
