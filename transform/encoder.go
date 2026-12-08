package transform

import (
	"fmt"

	"github.com/its-ernest/skgo"
)

// OneHotEncoder encodes categorical features as a one-hot numeric matrix.
//
// Each feature column is treated as a categorical variable. During Fit, the
// encoder learns the unique categories present in each column. During Transform,
// each category is replaced with a one-hot vector (1 for the category, 0 for
// others). The output matrix has one column per category per original feature.
//
// Use OneHotEncoder when you have categorical features (e.g., "red", "blue",
// "green") that need to be converted to numeric form for a model.
//
// Call Fit before Transform or FitTransform. Each row of X represents one
// sample and each column one categorical feature.
type OneHotEncoder struct {
	categories   [][]string // categories per feature
	featureNames []string   // original feature names
	fitted       bool
}

// NewOneHotEncoder returns a OneHotEncoder ready to be fitted with Fit.
func NewOneHotEncoder() *OneHotEncoder { return &OneHotEncoder{} }

// Fit learns the unique categories for each feature column from X.
//
// X must be a non-empty rectangular matrix of string values. Each column
// represents one categorical feature. The categories are sorted
// alphabetically for deterministic output.
//
// Returns ErrInvalidInput when X is empty or ragged.
func (e *OneHotEncoder) Fit(X [][]string) error {
	if len(X) == 0 {
		return fmt.Errorf("%w: empty feature matrix", skgo.ErrInvalidInput)
	}
	cols := len(X[0])
	if cols == 0 {
		return fmt.Errorf("%w: feature matrix has zero columns", skgo.ErrInvalidInput)
	}
	for i, row := range X {
		if len(row) != cols {
			return fmt.Errorf("%w: row %d has %d columns, want %d", skgo.ErrInvalidInput, i, len(row), cols)
		}
	}

	e.categories = make([][]string, cols)
	e.featureNames = make([]string, cols)
	for j := 0; j < cols; j++ {
		seen := make(map[string]struct{})
		for i := 0; i < len(X); i++ {
			seen[X[i][j]] = struct{}{}
		}
		cats := make([]string, 0, len(seen))
		for cat := range seen {
			cats = append(cats, cat)
		}
		// Sort for deterministic order
		for i := 0; i < len(cats); i++ {
			for k := i + 1; k < len(cats); k++ {
				if cats[i] > cats[k] {
					cats[i], cats[k] = cats[k], cats[i]
				}
			}
		}
		e.categories[j] = cats
		e.featureNames[j] = fmt.Sprintf("feature_%d", j)
	}
	e.fitted = true
	return nil
}

// Transform applies one-hot encoding to X using the categories learned during Fit.
//
// The encoder must be fitted with Fit before calling Transform. X must have the
// same number of features the encoder was fitted on.
//
// Unknown categories (not seen during Fit) are encoded as all zeros.
//
// Returns a dense matrix where each original feature column is expanded into
// one column per category. Returns ErrNotFitted if the encoder has not been
// fitted, or ErrInvalidInput when X is malformed or has the wrong number of
// features.
func (e *OneHotEncoder) Transform(X [][]string) ([][]float64, error) {
	if !e.fitted {
		return nil, skgo.ErrNotFitted
	}
	if len(X) == 0 {
		return nil, fmt.Errorf("%w: empty feature matrix", skgo.ErrInvalidInput)
	}
	cols := len(X[0])
	if cols != len(e.categories) {
		return nil, fmt.Errorf("%w: model expects %d features, got %d", skgo.ErrInvalidInput, len(e.categories), cols)
	}
	for i, row := range X {
		if len(row) != cols {
			return nil, fmt.Errorf("%w: row %d has %d columns, want %d", skgo.ErrInvalidInput, i, len(row), cols)
		}
	}

	// Compute output width: sum of categories per feature
	outCols := 0
	for _, cats := range e.categories {
		outCols += len(cats)
	}

	out := make([][]float64, len(X))
	for i := range out {
		out[i] = make([]float64, outCols)
	}

	// Build category index maps for fast lookup
	catIndex := make([]map[string]int, len(e.categories))
	for j, cats := range e.categories {
		catIndex[j] = make(map[string]int, len(cats))
		for k, cat := range cats {
			catIndex[j][cat] = k
		}
	}

	colOffset := 0
	for j := 0; j < cols; j++ {
		cats := e.categories[j]
		idxMap := catIndex[j]
		for i := 0; i < len(X); i++ {
			cat := X[i][j]
			if k, ok := idxMap[cat]; ok {
				out[i][colOffset+k] = 1.0
			}
			// Unknown categories remain all zeros
		}
		colOffset += len(cats)
	}
	return out, nil
}

// FitTransform fits the encoder on X and transforms X in one call.
//
// It is equivalent to calling Fit followed by Transform. Returns an error if
// X is malformed.
func (e *OneHotEncoder) FitTransform(X [][]string) ([][]float64, error) {
	if err := e.Fit(X); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// Categories returns the learned categories for each feature. Only valid after
// a successful call to Fit.
func (e *OneHotEncoder) Categories() [][]string {
	out := make([][]string, len(e.categories))
	for i := range e.categories {
		out[i] = make([]string, len(e.categories[i]))
		copy(out[i], e.categories[i])
	}
	return out
}

// LabelEncoder maps string labels to contiguous integers and back.
//
// During Fit, the encoder learns the unique labels and assigns each an integer
// index (0, 1, 2, ...). Transform converts labels to their indices.
// InverseTransform converts indices back to labels.
//
// Use LabelEncoder to convert string class labels (e.g., "spam", "ham") to
// integers required by classifiers.
//
// Call Fit before Transform, InverseTransform, or FitTransform.
type LabelEncoder struct {
	classes    []string
	classToIdx map[string]int
	fitted     bool
}

// NewLabelEncoder returns a LabelEncoder ready to be fitted with Fit.
func NewLabelEncoder() *LabelEncoder { return &LabelEncoder{} }

// Fit learns the unique labels from y and assigns each an integer index.
//
// y must be a non-empty slice of strings. Labels are sorted alphabetically
// for deterministic indexing.
//
// Returns ErrInvalidInput when y is empty.
func (e *LabelEncoder) Fit(y []string) error {
	if len(y) == 0 {
		return fmt.Errorf("%w: empty labels", skgo.ErrInvalidInput)
	}
	seen := make(map[string]struct{})
	for _, v := range y {
		seen[v] = struct{}{}
	}
	e.classes = make([]string, 0, len(seen))
	for v := range seen {
		e.classes = append(e.classes, v)
	}
	// Sort for deterministic order
	for i := 0; i < len(e.classes); i++ {
		for j := i + 1; j < len(e.classes); j++ {
			if e.classes[i] > e.classes[j] {
				e.classes[i], e.classes[j] = e.classes[j], e.classes[i]
			}
		}
	}
	e.classToIdx = make(map[string]int, len(e.classes))
	for i, v := range e.classes {
		e.classToIdx[v] = i
	}
	e.fitted = true
	return nil
}

// Transform converts labels to their integer indices.
//
// The encoder must be fitted with Fit before calling Transform.
//
// Returns ErrNotFitted if the encoder has not been fitted, or ErrInvalidInput
// if an unknown label is encountered.
func (e *LabelEncoder) Transform(y []string) ([]int, error) {
	if !e.fitted {
		return nil, skgo.ErrNotFitted
	}
	out := make([]int, len(y))
	for i, v := range y {
		idx, ok := e.classToIdx[v]
		if !ok {
			return nil, fmt.Errorf("%w: unknown label %q", skgo.ErrInvalidInput, v)
		}
		out[i] = idx
	}
	return out, nil
}

// InverseTransform converts integer indices back to labels.
//
// The encoder must be fitted with Fit before calling InverseTransform.
//
// Returns ErrNotFitted if the encoder has not been fitted, or ErrInvalidInput
// if an index is out of bounds.
func (e *LabelEncoder) InverseTransform(y []int) ([]string, error) {
	if !e.fitted {
		return nil, skgo.ErrNotFitted
	}
	out := make([]string, len(y))
	for i, idx := range y {
		if idx < 0 || idx >= len(e.classes) {
			return nil, fmt.Errorf("%w: index %d out of bounds [0, %d)", skgo.ErrInvalidInput, idx, len(e.classes))
		}
		out[i] = e.classes[idx]
	}
	return out, nil
}

// FitTransform fits the encoder on y and transforms y in one call.
//
// It is equivalent to calling Fit followed by Transform. Returns an error if
// y is empty.
func (e *LabelEncoder) FitTransform(y []string) ([]int, error) {
	if err := e.Fit(y); err != nil {
		return nil, err
	}
	return e.Transform(y)
}

// Classes returns the sorted unique labels learned during Fit. Only valid
// after a successful call to Fit.
func (e *LabelEncoder) Classes() []string {
	out := make([]string, len(e.classes))
	copy(out, e.classes)
	return out
}
