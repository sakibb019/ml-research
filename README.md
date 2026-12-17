# ML Research

A small, modular Python project for machine-learning experiments.

## Project layout

```text
ml-research/
├── pyproject.toml
├── README.md
├── data/
│   ├── raw/          # Original, immutable data
│   └── processed/    # Generated datasets (not committed)
├── notebooks/        # Exploratory analysis
├── outputs/
│   ├── figures/
│   └── models/
├── src/
│   └── ml_research/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── training.py
│       ├── evaluation.py
│       └── visualization.py
└── tests/
```

## Setup

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
```

Place source datasets in `data/raw/`. Keep generated datasets, trained models,
and figures in `data/processed/` and `outputs/`.

The modules provide starter functions; add experiment-specific data paths,
features, model choices, and metrics as the research question takes shape.

