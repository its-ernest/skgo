# DOCS_GUIDE.md

# SKGo Documentation Guidelines

This document defines the documentation standards for SKGo.

All contributors, including AI coding agents, MUST follow these guidelines when creating, updating, or reviewing documentation.

The primary objective is simple:

**Make SKGo easy to understand, easy to learn, and easy to use.**

Documentation must serve developers consuming SKGo's public APIs. It should not read like internal engineering notes or academic machine learning material.

---

## 1. Documentation Philosophy

SKGo documentation must be:

- Simple and direct.
- Practical rather than theoretical.
- Focused on real developer use cases.
- Consistent across packages.
- Accurate to the actual implementation.
- Supported by working code examples.

Assume the reader is a Go developer who understands programming but may not have extensive machine learning experience.

Do not assume the reader understands mathematical terminology, statistical theory, or machine learning internals.

When technical terminology is necessary, explain it briefly using plain language.

Avoid lengthy explanations when a short example communicates the idea better.

## 2. Document the Public API First

Documentation must prioritize APIs that end developers interact with.

These include:

- Constructors.
- Configuration options.
- Model interfaces.
- Training methods.
- Prediction methods.
- Transformation methods.
- Evaluation methods.
- Preprocessing utilities.
- Pipelines.
- Model serialization.
- Dataset utilities.

For every public API, explain:

1. What it does.
2. When to use it.
3. Its parameters and expected input.
4. What it returns.
5. Possible errors.
6. A practical usage example.

Do not document internal implementation details unless they are necessary for understanding public behavior.

Internal packages and unexported functions do not need user-facing documentation.

## 3. Use Familiar Machine Learning Vocabulary

SKGo follows familiar terminology used by established machine learning libraries, particularly scikit-learn.

Prefer these terms:

| Term | Meaning |
|---|---|
| Estimator | A model or component that learns from data |
| Fit | Train or learn from data |
| Predict | Generate predictions |
| Transform | Convert or preprocess data |
| FitTransform | Learn transformations and apply them |
| Predictor | An object that generates predictions |
| Transformer | An object that transforms input data |
| Pipeline | A sequence of connected processing steps |
| Features | Input variables used by a model |
| Target | The value a model is learning to predict |
| Training data | Data used to train a model |
| Test data | Data used to evaluate a trained model |
| Hyperparameters | Configuration values specified before training |
| Metrics | Measurements used to evaluate model performance |

Do not introduce alternative terminology without a compelling reason.

Keep naming consistent between documentation, examples, package names, and public APIs.

## 4. Documentation Structure

Use the following documentation structure as the project grows:

```text
docs/
    getting-started.md
    concepts.md
    estimators.md
    preprocessing.md
    pipelines.md
    evaluation.md
    model-selection.md
    serialization.md
    algorithms/
        regression.md
        classification.md
        clustering.md
        ensemble.md
    examples/
        house-price-prediction.md
        customer-classification.md
        customer-segmentation.md
```

Do not create empty documentation files just to satisfy this structure.

Create documentation when the corresponding functionality exists.

The README should remain a short project introduction, installation guide, and quick-start reference.

Detailed explanations belong in `docs/`.

## 5. Writing API Documentation

Every exported Go type, function, method, and constant should have an appropriate GoDoc comment.

GoDoc comments must:

- Start with the exported identifier's name.
- Explain its purpose.
- Describe important behavior.
- Mention relevant constraints.
- Avoid repeating the identifier's name without adding information.

Example:

```go
// Regression implements ordinary least squares linear regression.
//
// It learns a linear relationship between input features and a
// continuous target value.
type Regression struct {
}
```

For public methods:

```go
// Fit trains the regression model using the provided features
// and target values.
//
// The number of samples in X must match the length of y.
func (r *Regression) Fit(
    X [][]float64,
    y []float64,
) error {
    return nil
}
```

The examples above illustrate documentation style, not implementation requirements.

## 6. Practical Examples Are Mandatory

Whenever a public feature is documented, provide an example showing how an end developer would use it.

Examples must be:

- Complete enough to understand.
- Focused on one task.
- Written in idiomatic Go.
- Consistent with the actual public API.
- Free from imaginary methods or unsupported features.

Avoid examples that only demonstrate isolated internal functions.

### Example: Training a Regression Model

```go
model := linear.NewRegression()

if err := model.Fit(X, y); err != nil {
    return err
}

predictions, err := model.Predict(testX)
if err != nil {
    return err
}

fmt.Println(predictions)
```

Explain:

- `NewRegression` creates a regression estimator.
- `Fit` learns from the training dataset.
- `Predict` estimates target values for new samples.

### Example: Classification

Show how a developer can train a classifier and predict categories for unseen samples.

### Example: Preprocessing

Show how a developer can normalize or standardize features before training.

### Example: Evaluation

Show how a developer can measure model performance using an appropriate metric.

Examples must use actual implemented APIs. Never invent a public interface to make documentation look complete.

## 7. Explain Features Through Scenarios

Whenever possible, introduce functionality through realistic scenarios.

Prefer:

"Suppose you have customer transaction data and want to predict whether a customer will purchase a product."

Over:

"Classification is a supervised learning technique that maps feature vectors to discrete output classes."

The second explanation may be useful, but it should not be the opening explanation.

Use scenarios to establish context, then introduce the relevant ML concept.

Examples of useful scenarios:

| Scenario | Relevant functionality |
|---|---|
| Predicting house prices | Regression |
| Identifying fraudulent transactions | Classification |
| Grouping customers by purchasing behavior | Clustering |
| Preparing inconsistent input data | Preprocessing |
| Comparing multiple models | Model selection |
| Evaluating prediction quality | Metrics |

Scenarios must not imply that an algorithm guarantees a particular result.

## 8. Error Handling

Document errors that end developers may encounter.

For every public operation that returns an error, explain the relevant failure conditions.

Examples:

- Missing or empty training data.
- Mismatched feature and target lengths.
- Invalid feature dimensions.
- Unsupported input values.
- Prediction before fitting.
- Invalid model configuration.
- Serialization or loading failures.

Show idiomatic Go error handling:

```go
if err := model.Fit(X, y); err != nil {
    return fmt.Errorf("train model: %w", err)
}
```

Do not encourage ignoring errors.

Do not document errors that the implementation cannot actually produce.

## 9. Input and Output Documentation

Always explain the expected shape and meaning of data.

For example:

```go
X := [][]float64{
    {1200, 3},
    {1800, 4},
    {1500, 3},
}

y := []float64{
    200000,
    350000,
    275000,
}
```

Explain:

- Each row represents one sample.
- Each column represents one feature.
- Each target value corresponds to a sample.
- The number of samples in `X` must match the number of targets in `y`.

Document whether the API accepts dense matrices, slices, Gonum matrix types, or other input representations.

Never leave data representation ambiguous.

## 10. Algorithm Documentation

Each algorithm should have a dedicated explanation covering:

1. What the algorithm does.
2. When to use it.
3. A practical example.
4. Important configuration options.
5. Input requirements.
6. Relevant limitations.
7. Available evaluation metrics or considerations.

Keep mathematical explanations optional and concise.

If mathematical notation is necessary, explain the practical meaning of the equation.

Do not turn algorithm documentation into a research paper.

## 11. Configuration Documentation

Document configuration options with their actual defaults.

Example:

```go
model := ensemble.NewRandomForestClassifier(
    ensemble.WithTrees(100),
    ensemble.WithMaxDepth(8),
)
```

Explain:

- What each option controls.
- Its default value.
- Its accepted range or constraints.
- How changing it affects model behavior.

Never invent defaults or claim that an option improves accuracy universally.

## 12. Model Persistence

When model serialization is implemented, document:

- How to save a trained model.
- How to load a saved model.
- Supported serialization formats.
- Compatibility considerations.
- Invalid or corrupted model behavior.

Include a complete save-and-load example.

Do not claim that a model is portable across versions unless that compatibility is actually supported.

## 13. Code Example Standards

All code examples must:

- Compile against the current public API.
- Use realistic variable names.
- Handle errors.
- Avoid unnecessary abstractions.
- Avoid excessive comments.
- Import the correct packages.
- Prefer small, focused examples.

When an example is intended to be standalone, include all necessary imports and supporting declarations.

Run examples against the actual implementation whenever possible.

Prefer executable Go examples in package documentation or tests when appropriate.

## 14. Accuracy and Verification

This section is mandatory.

Documentation must never get ahead of the implementation.

Before documenting an API:

1. Inspect its actual exported declaration.
2. Read its implementation.
3. Verify its input and output types.
4. Verify its default configuration.
5. Check its error behavior.
6. Test the example against the current code.

Never:

- Invent methods.
- Invent configuration options.
- Invent algorithm capabilities.
- Claim unsupported behavior.
- Copy API signatures from scikit-learn without verifying their Go equivalents.
- Present planned features as implemented features.

If functionality is not implemented, identify it as planned only when appropriate.

## 15. Documentation Style

Use short paragraphs and descriptive headings.

Prefer:

"Fit trains the model using the supplied training data."

Avoid:

"The fitting procedure facilitates the acquisition of an internalized representation of the underlying data distribution."

Avoid unnecessary academic language, marketing language, and exaggerated claims.

Use tables when they improve clarity.

Use code blocks for API examples.

Do not repeat the same explanation across multiple documents. Link to the relevant documentation instead.

## 16. AI Agent Responsibilities

Any AI agent contributing to SKGo must follow these rules:

- Read this document before writing or modifying documentation.
- Inspect the actual source code before documenting public APIs.
- Keep documentation synchronized with implementation changes.
- Update examples when public APIs change.
- Never document hypothetical functionality as available functionality.
- Do not create documentation for internal implementation details unless requested.
- Prefer improving existing documentation over creating duplicate documents.
- Keep the README concise.
- Ensure all examples use recognizable machine learning vocabulary.
- Verify code examples before presenting them as working examples.

When implementing a new public feature, documentation should be considered part of the implementation, not an optional follow-up.

## Final Principle

SKGo documentation should make a Go developer productive without requiring them to study the SKGo source code.

**Explain what developers can do, show them how to do it, and tell them what to expect.**

Nothing more complicated than necessary.