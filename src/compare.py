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