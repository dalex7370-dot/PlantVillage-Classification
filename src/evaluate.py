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

def plot_confusion(cm, names, title, path):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names,
                ax=axes[0], cbar=False)
    axes[0].set_title("Counts")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=names, yticklabels=names,
                ax=axes[1], vmin=0, vmax=1, cbar=False)
    axes[1].set_title("Row-normalized (per-class recall)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
    fig.suptitle(f"Confusion matrix (test set): {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def pick_examples(preds_df, correct, n):
    """Correct: highest-confidence example per class. Incorrect: most confident mistakes,
    spread across as many true classes as possible."""
    subset = preds_df[preds_df["correct"] == correct].sort_values("confidence", ascending=False)
    if subset.empty:
        return subset
    picked = subset.groupby("true_label", sort=False).head(1)
    if len(picked) < n:
        rest = subset.drop(picked.index)
        picked = pd.concat([picked, rest.head(n - len(picked))])
    return picked.head(n)

def plot_examples(examples, data_root, title, path):
    if examples.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, f"No {title.lower()} on the test set", ha="center", va="center")
        ax.axis("off")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return
    cols = 4
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 4.4))
    axes = np.atleast_1d(axes).flatten()
    for ax, (_, r) in zip(axes, examples.iterrows()):
        with Image.open(Path(data_root) / r["path"]) as img:
            ax.imshow(img.convert("RGB"))
        color = "green" if r["correct"] else "red"
        ax.set_title(f"True: {short_class_name(r['true_label'])}\nPred: {short_class_name(r['pred_label'])}"
                     f" ({r['confidence']:.2f})", fontsize=9, color=color)
        ax.axis("off")
    for ax in axes[len(examples):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)