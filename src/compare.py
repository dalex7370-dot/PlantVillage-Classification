"""Compare the trained models side by side (run after evaluating both).

Run from the repository root:
    python src/compare.py

Outputs in results/:
    comparison.md                  - summary table for the report
    comparison_learning_curves.png - validation loss and macro-F1 per epoch for both models
    comparison_robustness.png      - macro-F1 under each simulated field condition
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import MODEL_NAMES
from utils import load_config, load_json, short_class_name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = Path(cfg["paths"]["results_dir"])

    available = [m for m in MODEL_NAMES if (res / m / "metrics.json").exists()]
    if not available:
        raise FileNotFoundError("No evaluated models found. Run train.py and evaluate.py first.")