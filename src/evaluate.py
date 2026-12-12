"""Evaluate a trained model on the held-out test set.

Run from the repository root (after training):
    python src/evaluate.py --model resnet18
    python src/evaluate.py --model simple_cnn

Outputs in results/<model>/:
    metrics.json               - accuracy, macro-F1, weighted-F1, per-class precision/recall/F1
    classification_report.txt
    confusion_matrix.png       - counts and row-normalized (recall) versions
    most_confused_pairs.csv    - the most common true -> predicted mistakes
    predictions.csv            - every test image with its prediction and confidence
    correct_examples.png / incorrect_examples.png
    robustness.csv / robustness.png - test accuracy and macro-F1 under simulated
                                      field conditions (blur, noise, darkness, JPEG)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from tqdm import tqdm

from dataset import corruption_names, make_loader
from model import MODEL_NAMES, build_model
from utils import ensure_dir, get_device, load_config, save_json, set_seed, short_class_name

@torch.no_grad()
def predict(model, loader, device, desc):
    model.eval()
    all_probs, all_labels, all_idx = [], [], []
    for images, labels, idx in tqdm(loader, desc=desc, leave=False):
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        all_probs.append(probs)
        all_labels.append(labels)
        all_idx.append(idx)
    probs = torch.cat(all_probs).numpy()
    return probs, torch.cat(all_labels).numpy(), torch.cat(all_idx).numpy()