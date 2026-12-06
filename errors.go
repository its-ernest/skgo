package skgo

import "errors"

// ErrNotImplemented is returned by estimator stubs that are declared in the
// public API but not yet implemented. It lets the packages compile and the
// roadmap advance incrementally without panicking.
var ErrNotImplemented = errors.New("skgo: not implemented")

// ErrInvalidInput is returned when training or prediction data is malformed,
// for example ragged rows, wrong dimensions, or non-finite values.
var ErrInvalidInput = errors.New("skgo: invalid input")

// ErrNotFitted is returned when Predict or Transform is called before Fit.
var ErrNotFitted = errors.New("skgo: estimator not fitted")
