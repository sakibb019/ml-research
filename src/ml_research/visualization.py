"""Plotting utilities for experiment results."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(
    model: Any,
    features: Any,
    target: Any,
    output_path: str | Path | None = None,
) -> None:
    """Plot a fitted classifier's confusion matrix, optionally saving the figure."""
    display = ConfusionMatrixDisplay.from_estimator(model, features, target)
    display.figure_.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        display.figure_.savefig(path, bbox_inches="tight")
    plt.close(display.figure_)

