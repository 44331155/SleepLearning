#!/usr/bin/env python3
"""
Plot training curves and confusion matrix from saved result files.

Inputs (default):
  - results/training_history.csv
  - results/confusion_matrix.csv

Outputs:
  - results/plots/curve_loss.png
  - results/plots/curve_accuracy.png
  - results/plots/curve_lr.png (if lr column exists)
  - results/plots/confusion_matrix.png
  - results/plots/confusion_matrix_norm.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]


def read_training_history_csv(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        raise FileNotFoundError(f"training_history.csv not found: {path}")

    cols: dict[str, list[float]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Invalid CSV (no header): {path}")

        for name in reader.fieldnames:
            cols[name] = []

        for row in reader:
            for k, v in row.items():
                if v is None or v == "":
                    continue
                try:
                    cols[k].append(float(v))
                except ValueError:
                    # keep non-numeric columns as empty / ignored
                    pass

    return cols


def plot_training_curves(cols: dict[str, list[float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Epoch axis
    if "epoch" in cols and len(cols["epoch"]) > 0:
        x = np.asarray(cols["epoch"], dtype=np.float64) + 1.0
    else:
        n = len(cols.get("loss", cols.get("accuracy", [])))
        x = np.arange(1, n + 1, dtype=np.float64)

    # Loss
    if "loss" in cols and len(cols["loss"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(x, cols["loss"], label="train_loss")
        if "val_loss" in cols and len(cols["val_loss"]) == len(cols["loss"]):
            plt.plot(x, cols["val_loss"], label="val_loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training / Validation Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "curve_loss.png", dpi=150)
        plt.close()

    # Accuracy
    if "accuracy" in cols and len(cols["accuracy"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(x, cols["accuracy"], label="train_accuracy")
        if "val_accuracy" in cols and len(cols["val_accuracy"]) == len(cols["accuracy"]):
            plt.plot(x, cols["val_accuracy"], label="val_accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training / Validation Accuracy")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "curve_accuracy.png", dpi=150)
        plt.close()

    # LR
    if "lr" in cols and len(cols["lr"]) > 0:
        plt.figure(figsize=(8, 5))
        plt.plot(x, cols["lr"], label="lr")
        plt.xlabel("Epoch")
        plt.ylabel("Learning rate")
        plt.title("Learning Rate")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "curve_lr.png", dpi=150)
        plt.close()


def read_confusion_matrix_csv(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"confusion_matrix.csv not found: {path}")
    cm = np.loadtxt(path, delimiter=",")
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape={cm.shape} from {path}")
    return cm.astype(np.int64)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path, normalize: bool) -> None:
    cm_f = cm.astype(np.float64)
    if normalize:
        row_sum = cm_f.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm_plot = cm_f / row_sum
    else:
        cm_plot = cm_f

    plt.figure(figsize=(7, 6))
    im = plt.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.colorbar(im, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            if normalize:
                s = f"{cm_plot[i, j]:.2f}"
            else:
                s = f"{int(cm[i, j])}"
            plt.text(j, i, s, ha="center", va="center", fontsize=9)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--stages", type=str, default=",".join(DEFAULT_STAGE_NAMES),
                        help="Comma-separated class names in order.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    stage_names = [s.strip() for s in args.stages.split(",") if s.strip()]

    hist_path = results_dir / "training_history.csv"
    cm_path = results_dir / "confusion_matrix.csv"

    cols = read_training_history_csv(hist_path)
    plot_training_curves(cols, plots_dir)

    cm = read_confusion_matrix_csv(cm_path)
    if len(stage_names) != cm.shape[0]:
        # fallback: auto-generate names
        stage_names = [f"C{i}" for i in range(cm.shape[0])]

    plot_confusion_matrix(cm, stage_names, plots_dir / "confusion_matrix.png", normalize=False)
    plot_confusion_matrix(cm, stage_names, plots_dir / "confusion_matrix_norm.png", normalize=True)

    print(f"Saved plots to: {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())