package evaluate

import (
	"fmt"
	"math"

	"github.com/its-ernest/skgo"
)

// MeanSquaredError returns the average squared difference between yTrue and
// yPred, one value per sample.
//
// MSE measures the average squared error of a regression model's predictions.
// Lower values indicate better fit. Use it when you want to penalize large
// errors more heavily than MeanAbsoluteError.
//
// yTrue contains the actual target values and yPred contains the predicted
// values. Both must have the same length and be non-empty.
//
// Returns ErrInvalidInput when the slices differ in length or are empty.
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

// RootMeanSquaredError returns the square root of the Mean Squared Error.
//
// RMSE expresses the typical prediction error in the same units as the target,
// making it easier to interpret than MSE. Lower values indicate better fit.
//
// Returns ErrInvalidInput when yTrue and yPred differ in length or are empty.
func RootMeanSquaredError(yTrue, yPred []float64) (float64, error) {
	mse, err := MeanSquaredError(yTrue, yPred)
	if err != nil {
		return 0, err
	}
	return math.Sqrt(mse), nil
}

// MeanAbsoluteError returns the average absolute difference between yTrue and
// yPred, one value per sample.
//
// MAE measures the average error of a regression model's predictions without
// squaring, so it is less sensitive to outliers than MSE. Lower values
// indicate better fit.
//
// Returns ErrInvalidInput when the slices differ in length or are empty.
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

// R2 returns the coefficient of determination of yPred relative to yTrue.
//
// R^2 measures how well the predictions explain the variance in yTrue. A value
// of 1 means perfect predictions; a value of 0 means the model performs no
// better than predicting the mean of yTrue. Negative values indicate the model
// is worse than predicting the mean.
//
// Returns ErrInvalidInput when the slices differ in length, are empty, or
// yTrue has zero total variance.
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

// Accuracy returns the fraction of correct predictions, one value per sample.
//
// Accuracy measures the fraction of samples whose predicted label matches the
// true label. Use it for balanced classification problems. For imbalanced
// data, consider Precision, Recall, or F1 instead.
//
// yTrue contains the actual labels and yPred contains the predicted labels.
// Both must have the same length and be non-empty.
//
// Returns ErrInvalidInput when the slices differ in length or are empty.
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

// ConfusionMatrix returns a square confusion matrix and the sorted unique
// labels present in yTrue and yPred.
//
// Entry [i][j] counts samples whose true label is labels[i] and whose predicted
// label is labels[j]. The diagonal contains correct predictions; off-diagonal
// entries are errors. Use it to see which classes a classifier confuses.
//
// yTrue contains the actual labels and yPred contains the predicted labels.
// Both must have the same length.
//
// Returns ErrInvalidInput when the slices differ in length.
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

// Precision returns the macro-averaged precision over the labels present in the
// data.
//
// Precision measures the fraction of positive predictions that were correct,
// averaged across all labels. Higher values indicate fewer false positives.
//
// Returns ErrInvalidInput when yTrue and yPred differ in length or are empty.
func Precision(yTrue, yPred []int) (float64, error) { return prf(yTrue, yPred, 0) }

// Recall returns the macro-averaged recall over the labels present in the data.
//
// Recall measures the fraction of actual positives that were correctly
// identified, averaged across all labels. Higher values indicate fewer false
// negatives.
//
// Returns ErrInvalidInput when yTrue and yPred differ in length or are empty.
func Recall(yTrue, yPred []int) (float64, error) { return prf(yTrue, yPred, 1) }

// F1 returns the macro-averaged F1 score over the labels present in the data.
//
// F1 is the harmonic mean of precision and recall, averaged across all labels.
// It is useful when you want a single measure that balances precision and
// recall, especially on imbalanced data.
//
// Returns ErrInvalidInput when yTrue and yPred differ in length or are empty.
func F1(yTrue, yPred []int) (float64, error) { return prf(yTrue, yPred, 2) }

func checkRegression(yTrue, yPred []float64) error {
	if len(yTrue) != len(yPred) {
		return fmt.Errorf("%w: %d targets but %d predictions", skgo.ErrInvalidInput, len(yTrue), len(yPred))
	}
	if len(yTrue) == 0 {
		return fmt.Errorf("%w: empty targets", skgo.ErrInvalidInput)
	}
	return nil
}

// prf computes macro-averaged precision, recall, or F1 over the labels present.
// which selects the metric: 0 = precision, 1 = recall, 2 = F1.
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

// uniqueSorted returns the sorted unique labels present in a and b, plus an
// index mapping each label to its position.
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
