"""Evaluate every trained run on the six-class task and the recyclable vs general-trash task.

Usage:
  python evaluate.py --split test
  python evaluate.py --split realworld --data-dir data/real_world

Outputs (in results/): per-run CSV, mean/std summary per strategy, confusion-matrix PNGs.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from app.labels import CLASSES, GENERAL_TRASH_CLASS, RECYCLABLE_CLASSES
from app.baseline import build_baseline
from app.model import build_model
from data import DATA_DIR, EVAL_TF, build_splits

REC_IDS = [CLASSES.index(c) for c in RECYCLABLE_CLASSES]
TRASH_ID = CLASSES.index(GENERAL_TRASH_CLASS)


def get_loader(split, data_dir):
    if split == "test":
        _, eval_view, _, _, test_idx = build_splits(data_dir)
        return DataLoader(Subset(eval_view, test_idx), batch_size=64), np.arange(len(CLASSES))
    ds = datasets.ImageFolder(data_dir, transform=EVAL_TF)
    unknown = set(ds.classes) - set(CLASSES)
    if unknown:
        sys.exit(f"Unknown class folders in {data_dir}: {sorted(unknown)}")
    remap = np.array([CLASSES.index(c) for c in ds.classes])  # folder index -> global class id
    return DataLoader(ds, batch_size=64), remap


@torch.no_grad()
def collect(model, loader, remap, device):
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
        ys.append(remap[y.numpy()])
    return np.concatenate(ys), np.concatenate(ps)


def compute_metrics(y_true, probs):
    y_pred = probs.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASSES)), zero_division=0)

    # Binary task derived from the six labels: recyclable vs general trash
    bin_true = np.isin(y_true, REC_IDS)             # True = recyclable
    bin_pred = np.isin(y_pred, REC_IDS)             # from the predicted label
    bin_pred_prob = probs[:, REC_IDS].sum(1) >= 0.5  # from summed probabilities
    n_rec = max(bin_true.sum(), 1)

    return {
        "n_images": len(y_true),
        "n_trash": int((y_true == TRASH_ID).sum()),
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=range(len(CLASSES)), zero_division=0)),
        "trash_precision": float(prec[TRASH_ID]),
        "trash_recall": float(rec[TRASH_ID]),     # = general-trash recall in the binary task
        "trash_f1": float(f1[TRASH_ID]),
        "recyclable_recall": float((bin_pred & bin_true).sum() / n_rec),  # recyclables not sent to trash
        "binary_accuracy": float((bin_pred == bin_true).mean()),
        "binary_accuracy_prob": float((bin_pred_prob == bin_true).mean()),
    }


def save_confusion(cm, run, split):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{run} ({split})")
    fig.tight_layout()
    fig.savefig(f"results/confusion_{split}_{run}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "realworld"], default="test")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.weights_dir, "*_seed*.pt")))
    if not files:
        sys.exit("No trained runs found. Run train.py first (weights/<strategy>_seed<n>.pt).")

    os.makedirs("results", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader, remap = get_loader(args.split, args.data_dir)

    rows = []
    for path in files:
        run = os.path.splitext(os.path.basename(path))[0]
        model = build_baseline() if run.startswith("baseline") else build_model()
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device).eval()
        y_true, probs = collect(model, loader, remap, device)
        cm = confusion_matrix(y_true, probs.argmax(1), labels=range(len(CLASSES)))
        save_confusion(cm, run, args.split)
        rows.append({"run": run, "strategy": run.rsplit("_seed", 1)[0], **compute_metrics(y_true, probs)})

    df = pd.DataFrame(rows)
    df.to_csv(f"results/per_run_{args.split}.csv", index=False)
    summary = df.drop(columns=["run", "n_images", "n_trash"]).groupby("strategy").agg(["mean", "std"]).round(3)
    summary.to_csv(f"results/summary_{args.split}.csv")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print(f"\nImages evaluated: {df['n_images'].iloc[0]} (general trash: {df['n_trash'].iloc[0]})")
    print("\nPer run:\n", df.round(3).to_string(index=False))
    print("\nMean / std per strategy:\n", summary)


if __name__ == "__main__":
    main()
