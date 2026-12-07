// Package pipeline chains transformers and a final estimator into a single
// object, so preprocessing and prediction stay consistent between training and
// inference.
//
// Use Pipeline when you want to apply the same transformations at fit time and
// predict time without managing them separately. A common pattern is to scale
// features before fitting a regression model.
//
// All estimators and transformers implement the contracts declared in the root
// skgo package.
package pipeline

import (
	"fmt"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/validation"
)

// Step is a named transformer in a Pipeline. Steps are applied in the order
// they are provided to New.
type Step struct {
	// Name is an optional label for the step, used in error messages.
	Name string
	// Transformer is the transformer applied by this step.
	Transformer skgo.Transformer
}

// Pipeline applies a sequence of transformers and then fits a final estimator.
// Construct one with New. The zero value is not usable.
//
// Fit transforms X through every step and then fits the final estimator on the
// transformed data. Predict and Score delegate to the final estimator after
// applying the same transformations, so preprocessing stays consistent between
// training and inference.
type Pipeline struct {
	steps  []Step
	final  skgo.Estimator
	fitted bool
}

// New returns a Pipeline that applies steps in order and then fits final.
//
// final must implement skgo.Estimator. Use skgo.Regressor with Predict/Score
// or skgo.Classifier with PredictLabels.
func New(final skgo.Estimator, steps ...Step) *Pipeline {
	return &Pipeline{steps: steps, final: final}
}

// Fit transforms X through every step and fits the final estimator on the
// transformed data.
//
// X must be a non-empty rectangular matrix and y must contain one target per
// sample. Both must have the same length. Every step must have a non-nil
// Transformer.
//
// Returns ErrInvalidInput when X or y is malformed, or an error from any step
// or the final estimator.
func (p *Pipeline) Fit(X [][]float64, y []float64) error {
	transformed, err := p.apply(X, true)
	if err != nil {
		return err
	}
	if err := p.final.Fit(transformed, y); err != nil {
		return err
	}
	p.fitted = true
	return nil
}

// Transform applies only the transformer steps to X and returns the result.
//
// It does not fit or use the final estimator. The pipeline must be fitted
// before calling Transform because each step must be fitted first.
//
// Returns ErrNotFitted if the pipeline has not been fitted, or ErrInvalidInput
// when X is malformed.
func (p *Pipeline) Transform(X [][]float64) ([][]float64, error) {
	return p.apply(X, false)
}

// Predict transforms X and delegates to the final estimator, which must be a
// skgo.Regressor. It returns one prediction per row of X.
//
// Use this when the final estimator predicts a continuous target. The pipeline
// must be fitted before calling Predict.
//
// Returns ErrNotFitted if the pipeline has not been fitted, an error when the
// final estimator is not a regressor, or ErrInvalidInput when X is malformed.
func (p *Pipeline) Predict(X [][]float64) ([]float64, error) {
	reg, ok := p.final.(skgo.Regressor)
	if !ok {
		return nil, fmt.Errorf("pipeline: final estimator is not a regressor")
	}
	if !p.fitted {
		return nil, skgo.ErrNotFitted
	}
	transformed, err := p.apply(X, false)
	if err != nil {
		return nil, err
	}
	return reg.Predict(transformed)
}

// PredictLabels transforms X and delegates to the final estimator, which must
// be a skgo.Classifier. It returns one class label per row of X.
//
// Use this when the final estimator predicts discrete class labels. The
// pipeline must be fitted before calling PredictLabels.
//
// Returns ErrNotFitted if the pipeline has not been fitted, an error when the
// final estimator is not a classifier, or ErrInvalidInput when X is malformed.
func (p *Pipeline) PredictLabels(X [][]float64) ([]int, error) {
	clf, ok := p.final.(skgo.Classifier)
	if !ok {
		return nil, fmt.Errorf("pipeline: final estimator is not a classifier")
	}
	if !p.fitted {
		return nil, skgo.ErrNotFitted
	}
	transformed, err := p.apply(X, false)
	if err != nil {
		return nil, err
	}
	return clf.Predict(transformed)
}

// Score returns the R^2 score of the final regressor on X relative to y.
//
// Use this when the final estimator is a skgo.Regressor. The pipeline must be
// fitted before calling Score.
//
// Returns ErrNotFitted if the pipeline has not been fitted, an error when the
// final estimator is not a regressor, or ErrInvalidInput when X or y is
// malformed.
func (p *Pipeline) Score(X [][]float64, y []float64) (float64, error) {
	reg, ok := p.final.(skgo.Regressor)
	if !ok {
		return 0, fmt.Errorf("pipeline: final estimator is not a regressor")
	}
	if !p.fitted {
		return 0, skgo.ErrNotFitted
	}
	transformed, err := p.apply(X, false)
	if err != nil {
		return 0, err
	}
	return reg.Score(transformed, y)
}

func (p *Pipeline) apply(X [][]float64, fit bool) ([][]float64, error) {
	if err := validation.Matrix(X); err != nil {
		return nil, err
	}
	cur := X
	for _, s := range p.steps {
		if s.Transformer == nil {
			return nil, fmt.Errorf("pipeline: step %q has nil transformer", s.Name)
		}
		var err error
		if fit {
			cur, err = s.Transformer.FitTransform(cur)
		} else {
			cur, err = s.Transformer.Transform(cur)
		}
		if err != nil {
			return nil, fmt.Errorf("pipeline: step %q: %w", s.Name, err)
		}
	}
	return cur, nil
}
