"""Shared dataset code so train.py and evaluate.py always use identical splits."""
import os

from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms

from app.labels import CLASSES

DATA_DIR = os.getenv("DATA_DIR", "data/trashnet")
SPLIT_SEED = 42  # fixed: every run and every strategy sees the same train/val/test split

_norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), _norm,
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), _norm,
])


def build_splits(data_dir: str = DATA_DIR):
    """Stratified 70/15/15 split, so the small 'trash' class appears in every split.

    Returns (train_view, eval_view, train_idx, val_idx, test_idx). Both views index the
    same files; train_view applies augmentation, eval_view does not.
    """
    train_view = datasets.ImageFolder(data_dir, transform=TRAIN_TF)
    eval_view = datasets.ImageFolder(data_dir, transform=EVAL_TF)
    if train_view.classes != CLASSES:
        raise ValueError(f"Expected class folders {CLASSES}, found {train_view.classes}")

    targets = train_view.targets
    idx = list(range(len(targets)))
    train_idx, rest = train_test_split(idx, test_size=0.30, stratify=targets, random_state=SPLIT_SEED)
    val_idx, test_idx = train_test_split(
        rest, test_size=0.50, stratify=[targets[i] for i in rest], random_state=SPLIT_SEED
    )
    return train_view, eval_view, train_idx, val_idx, test_idx
