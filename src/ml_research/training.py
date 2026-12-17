"""Model construction and training utilities."""

from typing import Any

from sklearn.pipeline import Pipeline


def train_model(
    model: Any,
    preprocessor: Any,
    features: Any,
    target: Any,
) -> Pipeline:
    """Fit a preprocessing-and-model pipeline and return the fitted pipeline."""
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipeline.fit(features, target)

