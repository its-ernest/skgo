// Package skgo is a lightweight, Go-native machine learning library inspired by
// the developer experience of scikit-learn.
//
// The root package defines the core contracts shared by every estimator,
// transformer, and pipeline. Concrete algorithms live in the consolidated
// sub-packages (model, transform, evaluate, pipeline, datasets) and implement
// these interfaces. The interfaces are intentionally small and use plain Go
// data structures so that models stay easy to serialize, compose, and deploy.
package skgo

// Estimator is the common contract for anything that learns from data.
//
// Fit mutates the receiver and returns an error when the training data is
// invalid or the optimization fails.
type Estimator interface {
	Fit(X [][]float64, y []float64) error
}

// Regressor is an Estimator that predicts continuous targets.
type Regressor interface {
	Estimator
	// Predict returns one prediction per row of X.
	Predict(X [][]float64) ([]float64, error)
	// Score reports the coefficient of determination R^2 of the predictions.
	Score(X [][]float64, y []float64) (float64, error)
}

// Classifier is an Estimator that predicts discrete class labels.
type Classifier interface {
	Estimator
	// Predict returns one class label per row of X.
	Predict(X [][]float64) ([]int, error)
	// Score reports mean accuracy of the predictions.
	Score(X [][]float64, y []int) (float64, error)
}

// Transformer learns a transformation from data and applies it.
type Transformer interface {
	Fit(X [][]float64) error
	Transform(X [][]float64) ([][]float64, error)
	FitTransform(X [][]float64) ([][]float64, error)
}

// Clusterer groups unlabeled samples.
type Clusterer interface {
	Estimator
	// Predict assigns each row of X to a cluster.
	Predict(X [][]float64) ([]int, error)
	// FitPredict fits the model and returns the cluster assignment of X.
	FitPredict(X [][]float64) ([]int, error)
}

// Reducer is a Transformer that can map data back to the original space,
// such as a dimensionality-reduction method.
type Reducer interface {
	Transformer
	// InverseTransform maps transformed samples back to the input space.
	InverseTransform(X [][]float64) ([][]float64, error)
}
