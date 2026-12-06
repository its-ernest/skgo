package model

import "github.com/its-ernest/skgo"

// This file declares the remaining estimator surface as stubs. Each type
// satisfies its skgo interface and returns skgo.ErrNotImplemented until the
// corresponding roadmap item lands. Stubs keep the consolidated package layout
// concrete and the public API reviewable before the algorithms are written.

// --- Regression ---

// Ridge is an L2-regularized linear regressor (planned).
type Ridge struct{}

// NewRidge returns a Ridge stub.
func NewRidge() *Ridge { return &Ridge{} }

// Fit implements skgo.Regressor.
func (m *Ridge) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Regressor.
func (m *Ridge) Predict(X [][]float64) ([]float64, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Regressor.
func (m *Ridge) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// Lasso is an L1-regularized linear regressor (planned).
type Lasso struct{}

// NewLasso returns a Lasso stub.
func NewLasso() *Lasso { return &Lasso{} }

// Fit implements skgo.Regressor.
func (m *Lasso) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Regressor.
func (m *Lasso) Predict(X [][]float64) ([]float64, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Regressor.
func (m *Lasso) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// ElasticNet combines L1 and L2 regularization (planned).
type ElasticNet struct{}

// NewElasticNet returns an ElasticNet stub.
func NewElasticNet() *ElasticNet { return &ElasticNet{} }

// Fit implements skgo.Regressor.
func (m *ElasticNet) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Regressor.
func (m *ElasticNet) Predict(X [][]float64) ([]float64, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Regressor.
func (m *ElasticNet) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// KNeighborsRegressor predicts by averaging nearby targets (planned).
type KNeighborsRegressor struct{}

// NewKNeighborsRegressor returns a KNeighborsRegressor stub.
func NewKNeighborsRegressor() *KNeighborsRegressor { return &KNeighborsRegressor{} }

// Fit implements skgo.Regressor.
func (m *KNeighborsRegressor) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Regressor.
func (m *KNeighborsRegressor) Predict(X [][]float64) ([]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Regressor.
func (m *KNeighborsRegressor) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// --- Classification ---

// LogisticRegression is a linear classifier (planned).
type LogisticRegression struct{}

// NewLogisticRegression returns a LogisticRegression stub.
func NewLogisticRegression() *LogisticRegression { return &LogisticRegression{} }

// Fit implements skgo.Classifier.
func (m *LogisticRegression) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *LogisticRegression) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *LogisticRegression) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// KNeighborsClassifier predicts by majority vote of neighbors (planned).
type KNeighborsClassifier struct{}

// NewKNeighborsClassifier returns a KNeighborsClassifier stub.
func NewKNeighborsClassifier() *KNeighborsClassifier { return &KNeighborsClassifier{} }

// Fit implements skgo.Classifier.
func (m *KNeighborsClassifier) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *KNeighborsClassifier) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *KNeighborsClassifier) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// GaussianNB is a Gaussian Naive Bayes classifier (planned).
type GaussianNB struct{}

// NewGaussianNB returns a GaussianNB stub.
func NewGaussianNB() *GaussianNB { return &GaussianNB{} }

// Fit implements skgo.Classifier.
func (m *GaussianNB) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Classifier.
func (m *GaussianNB) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Classifier.
func (m *GaussianNB) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// MultinomialNB is a multinomial Naive Bayes classifier (planned).
type MultinomialNB struct{}

// NewMultinomialNB returns a MultinomialNB stub.
func NewMultinomialNB() *MultinomialNB { return &MultinomialNB{} }

// Fit implements skgo.Classifier.
func (m *MultinomialNB) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Classifier.
func (m *MultinomialNB) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Classifier.
func (m *MultinomialNB) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// BernoulliNB is a Bernoulli Naive Bayes classifier (planned).
type BernoulliNB struct{}

// NewBernoulliNB returns a BernoulliNB stub.
func NewBernoulliNB() *BernoulliNB { return &BernoulliNB{} }

// Fit implements skgo.Classifier.
func (m *BernoulliNB) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Classifier.
func (m *BernoulliNB) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Classifier.
func (m *BernoulliNB) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// SVC is a support-vector classifier (planned).
type SVC struct{}

// NewSVC returns an SVC stub.
func NewSVC() *SVC { return &SVC{} }

// Fit implements skgo.Classifier.
func (m *SVC) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Classifier.
func (m *SVC) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Classifier.
func (m *SVC) Score(X [][]float64, y []int) (float64, error) { return 0, skgo.ErrNotImplemented }

// SVR is a support-vector regressor (planned).
type SVR struct{}

// NewSVR returns an SVR stub.
func NewSVR() *SVR { return &SVR{} }

// Fit implements skgo.Regressor.
func (m *SVR) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Regressor.
func (m *SVR) Predict(X [][]float64) ([]float64, error) { return nil, skgo.ErrNotImplemented }

// Score implements skgo.Regressor.
func (m *SVR) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// DecisionTreeClassifier is a classification tree (planned).
type DecisionTreeClassifier struct{}

// NewDecisionTreeClassifier returns a DecisionTreeClassifier stub.
func NewDecisionTreeClassifier() *DecisionTreeClassifier { return &DecisionTreeClassifier{} }

// Fit implements skgo.Classifier.
func (m *DecisionTreeClassifier) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *DecisionTreeClassifier) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *DecisionTreeClassifier) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// DecisionTreeRegressor is a regression tree (planned).
type DecisionTreeRegressor struct{}

// NewDecisionTreeRegressor returns a DecisionTreeRegressor stub.
func NewDecisionTreeRegressor() *DecisionTreeRegressor { return &DecisionTreeRegressor{} }

// Fit implements skgo.Regressor.
func (m *DecisionTreeRegressor) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Regressor.
func (m *DecisionTreeRegressor) Predict(X [][]float64) ([]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Regressor.
func (m *DecisionTreeRegressor) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// RandomForestClassifier is an ensemble of trees (planned).
type RandomForestClassifier struct{}

// NewRandomForestClassifier returns a RandomForestClassifier stub.
func NewRandomForestClassifier() *RandomForestClassifier { return &RandomForestClassifier{} }

// Fit implements skgo.Classifier.
func (m *RandomForestClassifier) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *RandomForestClassifier) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *RandomForestClassifier) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// RandomForestRegressor is an ensemble of regression trees (planned).
type RandomForestRegressor struct{}

// NewRandomForestRegressor returns a RandomForestRegressor stub.
func NewRandomForestRegressor() *RandomForestRegressor { return &RandomForestRegressor{} }

// Fit implements skgo.Regressor.
func (m *RandomForestRegressor) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Regressor.
func (m *RandomForestRegressor) Predict(X [][]float64) ([]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Regressor.
func (m *RandomForestRegressor) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// GradientBoostingClassifier is a boosting ensemble (planned).
type GradientBoostingClassifier struct{}

// NewGradientBoostingClassifier returns a GradientBoostingClassifier stub.
func NewGradientBoostingClassifier() *GradientBoostingClassifier {
	return &GradientBoostingClassifier{}
}

// Fit implements skgo.Classifier.
func (m *GradientBoostingClassifier) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *GradientBoostingClassifier) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *GradientBoostingClassifier) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// GradientBoostingRegressor is a boosting ensemble (planned).
type GradientBoostingRegressor struct{}

// NewGradientBoostingRegressor returns a GradientBoostingRegressor stub.
func NewGradientBoostingRegressor() *GradientBoostingRegressor {
	return &GradientBoostingRegressor{}
}

// Fit implements skgo.Regressor.
func (m *GradientBoostingRegressor) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Regressor.
func (m *GradientBoostingRegressor) Predict(X [][]float64) ([]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Regressor.
func (m *GradientBoostingRegressor) Score(X [][]float64, y []float64) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// ExtraTreesClassifier is a randomized-tree ensemble (planned).
type ExtraTreesClassifier struct{}

// NewExtraTreesClassifier returns an ExtraTreesClassifier stub.
func NewExtraTreesClassifier() *ExtraTreesClassifier { return &ExtraTreesClassifier{} }

// Fit implements skgo.Classifier.
func (m *ExtraTreesClassifier) Fit(X [][]float64, y []float64) error {
	return skgo.ErrNotImplemented
}

// Predict implements skgo.Classifier.
func (m *ExtraTreesClassifier) Predict(X [][]float64) ([]int, error) {
	return nil, skgo.ErrNotImplemented
}

// Score implements skgo.Classifier.
func (m *ExtraTreesClassifier) Score(X [][]float64, y []int) (float64, error) {
	return 0, skgo.ErrNotImplemented
}

// --- Clustering ---

// KMeans partitions samples into k clusters (planned).
type KMeans struct{}

// NewKMeans returns a KMeans stub.
func NewKMeans() *KMeans { return &KMeans{} }

// Fit implements skgo.Clusterer.
func (m *KMeans) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Clusterer.
func (m *KMeans) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// FitPredict implements skgo.Clusterer.
func (m *KMeans) FitPredict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// DBSCAN is a density-based clusterer (planned).
type DBSCAN struct{}

// NewDBSCAN returns a DBSCAN stub.
func NewDBSCAN() *DBSCAN { return &DBSCAN{} }

// Fit implements skgo.Clusterer.
func (m *DBSCAN) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Clusterer.
func (m *DBSCAN) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// FitPredict implements skgo.Clusterer.
func (m *DBSCAN) FitPredict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// Hierarchical is an agglomerative clusterer (planned).
type Hierarchical struct{}

// NewHierarchical returns a Hierarchical stub.
func NewHierarchical() *Hierarchical { return &Hierarchical{} }

// Fit implements skgo.Clusterer.
func (m *Hierarchical) Fit(X [][]float64, y []float64) error { return skgo.ErrNotImplemented }

// Predict implements skgo.Clusterer.
func (m *Hierarchical) Predict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// FitPredict implements skgo.Clusterer.
func (m *Hierarchical) FitPredict(X [][]float64) ([]int, error) { return nil, skgo.ErrNotImplemented }

// --- Dimensionality reduction ---

// PCA reduces dimensionality via principal components (planned).
type PCA struct{}

// NewPCA returns a PCA stub.
func NewPCA() *PCA { return &PCA{} }

// Fit implements skgo.Reducer.
func (m *PCA) Fit(X [][]float64) error { return skgo.ErrNotImplemented }

// Transform implements skgo.Reducer.
func (m *PCA) Transform(X [][]float64) ([][]float64, error) { return nil, skgo.ErrNotImplemented }

// FitTransform implements skgo.Reducer.
func (m *PCA) FitTransform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}

// InverseTransform implements skgo.Reducer.
func (m *PCA) InverseTransform(X [][]float64) ([][]float64, error) {
	return nil, skgo.ErrNotImplemented
}
