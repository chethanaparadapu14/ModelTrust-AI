# ModelTrust AI — Evaluation Metrics Contract

## 1. Objective

Convert verified model predictions into structured,
reproducible classification evaluation results.

The metrics engine must not train or modify models.

## 2. Input

The primary input is a TrainingResult produced by
the ModelTrust training engine.

Required information:

- Model name
- Splitting strategy
- Random state
- Training sample count
- Testing sample count
- Testing row indices
- Actual target labels
- Predicted target labels
- Training warnings
- Convergence status

## 3. Input validation

The metrics engine must verify:

- Input is a TrainingResult instance.
- Testing sample count is a positive integer.
- Actual and predicted labels are one-dimensional.
- Actual and predicted labels are non-empty.
- Actual and predicted label counts are equal.
- Label counts match the testing sample count.
- Testing index count matches the testing sample count.
- Testing indices are unique non-negative integers.
- Actual labels contain at least two classes.
- Labels are valid discrete classification targets.
- Labels contain no missing or non-finite values.
- Predicted classes belong to the actual class universe.

The engine must reject invalid inputs explicitly.

It must not silently remove or repair predictions.

The engine cannot independently establish dataset
identity or verify prediction provenance.

## 4. Accuracy

Accuracy is the number of correct predictions
divided by the total number of predictions.

Use sklearn.metrics.accuracy_score.

Return a floating-point value between zero and one.

## 5. Balanced accuracy

Balanced accuracy is the arithmetic mean of
recall across all actual target classes.

Use sklearn.metrics.balanced_accuracy_score.

Use adjusted=False.

Return a floating-point value between zero and one.

Balanced accuracy is the primary metric for
subsequent split-sensitivity analysis.

Accuracy remains a complementary metric.

## 6. Class-wise recall

Recall for each class is:

True positives divided by the number of
actual observations belonging to that class.

Use sklearn.metrics.recall_score with:

- average=None
- explicit class labels
- zero_division=0

Every actual class must be represented.

A class that is never predicted must receive
a recall value of zero.

## 7. Class support

Class support is the number of actual
testing observations belonging to each class.

Support must be a positive integer.

The sum of all class support values must equal
the testing sample count.

## 8. Confusion matrix

Use sklearn.metrics.confusion_matrix.

Use explicit class labels and normalize=None.

Rows represent actual classes.

Columns represent predicted classes.

Class ordering must be deterministic and shared
by the confusion matrix and class-wise metrics.

Use the sorted actual class labels.

Preserve original label values and types where
possible rather than converting all labels to strings.

The confusion matrix must contain non-negative
integer counts.

Its total must equal the testing sample count.

## 9. Internal consistency checks

Verify that:

- Accuracy equals the confusion matrix trace
  divided by the testing sample count.
- Balanced accuracy equals mean class-wise recall.
- Confusion matrix row totals equal class support.
- Class-wise recall equals the diagonal count
  divided by the corresponding class support.
- All metric values are finite.
- All accuracy and recall values are in [0, 1].

Use appropriate floating-point tolerances.

## 10. Output

Return a structured EvaluationResult.

Include:

- Model name
- Splitting strategy
- Random state
- Training sample count
- Testing sample count
- Accuracy
- Balanced accuracy
- Correct prediction count
- Incorrect prediction count
- Ordered class labels
- Class-wise recall
- Class support
- Confusion matrix
- Training warnings
- Convergence status

Use immutable tuples for ordered metric collections
and confusion matrix rows.

Provide a JSON-compatible dictionary representation.

Keep metric values at full available precision.

Percentage conversion and rounding belong to
the reporting layer.

## 11. Warning handling

Preserve training warnings and convergence status.

A convergence warning must not be silently discarded.

Calculated metrics describe the supplied predictions.

They do not establish that the model converged
or that its predictions are suitable for deployment.

## 12. Error handling

Define a dedicated EvaluationError exception.

Reject malformed or inconsistent prediction results.

Do not silently substitute missing metrics.

Do not mutate the supplied TrainingResult.

## 13. Scope

Supported:

- Binary classification
- Multiclass classification
- Numerical discrete labels
- String labels
- Unweighted evaluation

Not included in this stage:

- Regression metrics
- Multilabel classification
- Probability-based metrics
- ROC-AUC
- Sample weighting
- Group-level uncertainty
- Statistical significance testing
- Hyperparameter optimization
- Deployment approval

## 14. Verification requirements

Test:

- Perfect predictions
- Completely incorrect predictions
- Imbalanced binary classification
- Multiclass classification
- String labels
- Classes never predicted
- Invalid prediction counts
- Invalid target labels
- Unknown predicted classes
- Invalid testing indices
- Confusion matrix consistency
- Warning preservation
- Input protection
- Independent sklearn metric comparisons
- Real-world HAR and Parkinsons predictions
