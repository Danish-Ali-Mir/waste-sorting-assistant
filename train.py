"""Fine-tune MobileNetV2 on TrashNet with a chosen class-imbalance strategy.

Strategies for the small 'trash' class:
  none        plain cross-entropy (reference point)
  weights     cross-entropy with inverse-frequency class weights
  oversample  WeightedRandomSampler: minority samples are drawn more often (with augmentation,
              so repeated images are not identical)

Usage (from the project root, e.g. in Colab):
  python train.py --strategy weights --seed 0
Saves weights/<strategy>_seed<seed>.pt (best epoch by validation macro-F1).
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import models

from app.labels import CLASSES
from data import build_splits

parser = argparse.ArgumentParser()
parser.add_argument("--strategy", choices=["none", "weights", "oversample"], required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--workers", type=int, default=2)
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
run_name = f"{args.strategy}_seed{args.seed}"

train_view, eval_view, train_idx, val_idx, _ = build_splits()
train_targets = np.array(train_view.targets)[train_idx]
counts = np.bincount(train_targets, minlength=len(CLASSES))
print("Training images per class:", dict(zip(CLASSES, counts.tolist())))

train_ds = Subset(train_view, train_idx)
if args.strategy == "oversample":
    sample_weights = (1.0 / counts)[train_targets]
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_ds), replacement=True,
    )
    train_dl = DataLoader(train_ds, args.batch, sampler=sampler, num_workers=args.workers)
else:
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers)
val_dl = DataLoader(Subset(eval_view, val_idx), args.batch, num_workers=args.workers)

loss_weight = None
if args.strategy == "weights":
    loss_weight = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
model.to(device)
criterion = nn.CrossEntropyLoss(weight=loss_weight)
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

    # Select by macro-F1, not accuracy: accuracy can look fine while ignoring the small class
    if macro_f1 > best_f1:
        best_f1 = macro_f1
        torch.save(model.state_dict(), f"weights/{run_name}.pt")

with open(f"results/train_{run_name}.json", "w") as f:
    json.dump({"run": run_name, "train_counts": dict(zip(CLASSES, counts.tolist())),
               "best_val_macro_f1": best_f1, "history": history}, f, indent=2)
print(f"Saved weights/{run_name}.pt (best val macro-F1 {best_f1:.3f})")
