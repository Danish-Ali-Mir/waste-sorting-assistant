"""Train the baseline small CNN from scratch on TrashNet.

Same data split, augmentation, optimiser and model-selection rule (best validation macro-F1)
as train.py, so the comparison with the MobileNetV2 runs is fair. Plain cross-entropy
(no imbalance correction), like the 'none' strategy.

Usage (from the project root):
  python train_baseline.py --seed 0
Saves weights/baseline_seed<seed>.pt and results/train_baseline_seed<seed>.json.
evaluate.py picks these runs up automatically.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset

from app.baseline import SmallCNN, build_baseline
from app.labels import CLASSES
from data import build_splits

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=30)  # from scratch needs more epochs than fine-tuning
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--workers", type=int, default=2)
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
run_name = f"baseline_seed{args.seed}"

train_view, eval_view, train_idx, val_idx, _ = build_splits()
train_dl = DataLoader(Subset(train_view, train_idx), args.batch, shuffle=True, num_workers=args.workers)
val_dl = DataLoader(Subset(eval_view, val_idx), args.batch, num_workers=args.workers)

model = build_baseline().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"[{run_name}] SmallCNN with {n_params:,} parameters on {device}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

os.makedirs("weights", exist_ok=True)
os.makedirs("results", exist_ok=True)
best_f1, history = -1.0, []
for epoch in range(1, args.epochs + 1):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        criterion(model(x), y).backward()
        optimizer.step()

    model.eval()
    preds, truth = [], []
    with torch.no_grad():
        for x, y in val_dl:
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
            truth.append(y.numpy())
    preds, truth = np.concatenate(preds), np.concatenate(truth)
    acc = float((preds == truth).mean())
    macro_f1 = float(f1_score(truth, preds, average="macro"))
    history.append({"epoch": epoch, "val_acc": acc, "val_macro_f1": macro_f1})
    print(f"[{run_name}] epoch {epoch}/{args.epochs}  val acc {acc:.3f}  val macro-F1 {macro_f1:.3f}")

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        torch.save(model.state_dict(), f"weights/{run_name}.pt")

with open(f"results/train_{run_name}.json", "w") as f:
    json.dump({"run": run_name, "parameters": n_params, "best_val_macro_f1": best_f1,
               "history": history}, f, indent=2)
print(f"Saved weights/{run_name}.pt (best val macro-F1 {best_f1:.3f})")
