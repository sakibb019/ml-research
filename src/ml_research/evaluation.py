"""Model evaluation utilities."""

from typing import Any

from sklearn.metrics import accuracy_score, classification_report


def evaluate_classifier(model: Any, features: Any, target: Any) -> dict[str, Any]:
    """Return common classification metrics for a fitted model."""
    predictions = model.predict(features)
    return {
        "accuracy": accuracy_score(target, predictions),
        "classification_report": classification_report(
            target,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

