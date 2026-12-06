// Package pipeline chains transformers and a final estimator into a single
// object, so preprocessing and prediction stay consistent between training and
// inference.
package pipeline

import (
	"fmt"

	"github.com/its-ernest/skgo"
	"github.com/its-ernest/skgo/internal/validation"
)

// Step is a named transformer in a Pipeline.
type Step struct {
	Name        string
	Transformer skgo.Transformer
}

// Pipeline applies a sequence of transformers and then fits a final estimator.
// The zero value is not usable; construct one with New.
type Pipeline struct {
	steps  []Step
	final  skgo.Estimator
	fitted bool
}

// New returns a Pipeline that applies steps in order and then fits final.
func New(final skgo.Estimator, steps ...Step) *Pipeline {
	return &Pipeline{steps: steps, final: final}
}

// Fit transforms X through every step and fits the final estimator.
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

// Transform applies only the transformer steps (no final estimator).
func (p *Pipeline) Transform(X [][]float64) ([][]float64, error) {
	return p.apply(X, false)
}

// Predict transforms X and delegates to the final estimator, which must be a
// skgo.Regressor.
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

// PredictLabels transforms X and delegates to the final estimator, which must be
// a skgo.Classifier.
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

// Score returns the R^2 score of the final regressor.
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
