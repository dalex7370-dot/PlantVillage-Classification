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
    
    rows, per_class = [], {}
    for m in available:
        met = load_json(res / m / "metrics.json")
        summ = load_json(res / m / "training_summary.json")
        row = {"Model": m, "Parameters": f"{summ['trainable_parameters']:,}",
               "Epochs (best)": f"{summ['epochs_run']} ({summ['best_epoch']})",
               "Train time (min)": summ["training_minutes"],
               "Test accuracy": f"{met['accuracy']:.4f}", "Test macro-F1": f"{met['macro_f1']:.4f}"}
        rob_path = res / m / "robustness.csv"
        if rob_path.exists():
            rob = pd.read_csv(rob_path).set_index("condition")
            for cond in rob.index.drop("clean", errors="ignore"):
                row[f"Macro-F1 ({cond})"] = f"{rob.loc[cond, 'macro_f1']:.4f}"
        rows.append(row)
        per_class[m] = {short_class_name(c): v["f1"] for c, v in met["per_class"].items()}

    summary = pd.DataFrame(rows)
    pc = pd.DataFrame(per_class).round(4)
    pc.index.name = "Class (test F1)"
    with open(res / "comparison.md", "w") as f:
        f.write("# Model comparison (test set)\n\n")
        f.write("| " + " | ".join(summary.columns) + " |\n")
        f.write("|" + "---|" * len(summary.columns) + "\n")
        for _, r in summary.iterrows():
            f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
        f.write("\n\n## Per-class F1\n\n")
        f.write(pc.to_string())
        f.write("\n")
    print(summary.to_string(index=False))
    print()
    print(pc.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for m in available:
        h = load_json(res / m / "history.json")
        ep = range(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], marker="o", label=m)
        axes[1].plot(ep, h["val_macro_f1"], marker="o", label=m)
    for ax, t in zip(axes, ["Validation loss", "Validation macro-F1"]):
        ax.set_title(t)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(res / "comparison_learning_curves.png", dpi=150)
    plt.close(fig)

    robs = {m: pd.read_csv(res / m / "robustness.csv") for m in available if (res / m / "robustness.csv").exists()}
    if robs:
        conds = next(iter(robs.values()))["condition"].tolist()
        x = np.arange(len(conds))
        width = 0.8 / len(robs)
        fig, ax = plt.subplots(figsize=(8, 4))
        for k, (m, df) in enumerate(robs.items()):
            ax.bar(x + (k - (len(robs) - 1) / 2) * width, df["macro_f1"], width, label=m)
        ax.set_xticks(x, conds)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Test macro-F1")
        ax.set_title("Robustness to simulated field conditions")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(res / "comparison_robustness.png", dpi=150)
        plt.close(fig)

    print(f"\nSaved comparison to '{res}/'")

if __name__ == "__main__":
    main()