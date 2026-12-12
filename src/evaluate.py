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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    classes = cfg["data"]["classes"]
    names = [short_class_name(c) for c in classes]
    res_dir = ensure_dir(Path(cfg["paths"]["results_dir"]) / args.model)

    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / args.model / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found. Train first: python src/train.py --model {args.model}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg["models"][args.model]["pretrained"] = False  # weights come from the checkpoint
    model = build_model(args.model, len(classes), cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    print(f"Loaded {ckpt_path} (epoch {ckpt['epoch']}, val macro-F1 {ckpt['val_macro_f1']:.4f})")

    # ---- clean test set ----

    loader = make_loader(cfg, "test", train=False)
    probs, y_true, idx = predict(model, loader, device, "Test")
    y_pred = probs.argmax(1)
    labels = list(range(len(classes)))

    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    metrics = {
        "model": args.model,
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class": {
            c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for c, p, r, f, s in zip(classes, prec, rec, f1, support)
        },
    }
    save_json(metrics, res_dir / "metrics.json")
    report = classification_report(y_true, y_pred, labels=labels, target_names=names, digits=4, zero_division=0)
    (res_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion(cm, names, args.model, res_dir / "confusion_matrix.png")
    pairs = [(classes[i], classes[j], int(cm[i, j])) for i in labels for j in labels if i != j and cm[i, j] > 0]
    pd.DataFrame(sorted(pairs, key=lambda x: -x[2]), columns=["true_label", "pred_label", "count"]).to_csv(
        res_dir / "most_confused_pairs.csv", index=False)

    test_df = loader.dataset.df
    preds_df = pd.DataFrame({
        "path": test_df["path"].to_numpy()[idx],
        "true_label": [classes[i] for i in y_true],
        "pred_label": [classes[i] for i in y_pred],
        "confidence": probs.max(1),
        "correct": y_true == y_pred,
    })
    preds_df.to_csv(res_dir / "predictions.csv", index=False)

    n = cfg["evaluation"]["num_example_images"]
    root = cfg["data"]["root"]
    plot_examples(pick_examples(preds_df, True, n), root, f"Correct predictions: {args.model}",
                  res_dir / "correct_examples.png")
    plot_examples(pick_examples(preds_df, False, n), root, f"Incorrect predictions: {args.model}",
                  res_dir / "incorrect_examples.png")

    print(report)
    print(f"Test accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} "
          f"| errors {int((~preds_df['correct']).sum())}/{len(preds_df)}")

    # ---- robustness to simulated field conditions ----

    if not args.skip_robustness:
        rows = []
        for corruption in corruption_names():
            loader_c = make_loader(cfg, "test", train=False, corruption=corruption)
            p, t, _ = predict(model, loader_c, device, f"Robustness: {corruption}")
            yp = p.argmax(1)
            rows.append({"condition": corruption, "accuracy": accuracy_score(t, yp),
                         "macro_f1": f1_score(t, yp, average="macro", labels=labels, zero_division=0)})
            print(f"  {corruption:6s} acc {rows[-1]['accuracy']:.4f} macro-F1 {rows[-1]['macro_f1']:.4f}")
        rob = pd.DataFrame(rows)
        rob.to_csv(res_dir / "robustness.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(rob))
        ax.bar(x - 0.2, rob["accuracy"], 0.4, label="Accuracy")
        ax.bar(x + 0.2, rob["macro_f1"], 0.4, label="Macro-F1")
        ax.set_xticks(x, rob["condition"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Test performance under simulated field conditions: {args.model}")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(res_dir / "robustness.png", dpi=150)
        plt.close(fig)

    print(f"Saved results to '{res_dir}/'")

if __name__ == "__main__":
    main()