// Package model holds every estimator: supervised (regression, classification,
// ensemble, trees) and unsupervised (clustering, dimensionality reduction).
//
// All estimators implement the contracts declared in the root skgo package.
// Hyperparameters are configured with functional options, for example:
//
//	m := model.NewLinearRegression(model.WithFitIntercept(true))
package model
