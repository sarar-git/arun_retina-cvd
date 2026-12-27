"""Dataset over splits.csv. Images are small and few, so each split is held in memory."""
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from preprocess import cache_dir

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


def augment(rgb):
    """Horizontal flip, rotation within 15 degrees, small brightness/contrast change."""
    if torch.rand(1).item() < 0.5:
        rgb = rgb[:, ::-1]
    angle, contrast, brightness = (torch.rand(3) * 2 - 1).tolist()
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle * 15, 1.0)
    rgb = cv2.warpAffine(np.ascontiguousarray(rgb), matrix, (w, h))
    lit = rgb.max(axis=2, keepdims=True) > 0
    out = rgb.astype(np.float32) * (1 + 0.1 * contrast) + 255 * 0.05 * brightness
    return (np.clip(out, 0, 255) * lit).astype(np.uint8)


def select_rows(table, split, fold, folds):
    """Fold k is the test set, the next fold is validation, and the other folds are training."""
    val_fold = fold % folds + 1
    chosen = {"test": table.fold == fold, "val": table.fold == val_fold,
              "train": ~table.fold.isin([fold, val_fold])}[split]
    return table[chosen].reset_index(drop=True)


class FundusDataset(Dataset):
    def __init__(self, cfg, split, fold):
        table = pd.read_csv(cfg["work_dir"] / "splits.csv")
        self.rows = select_rows(table, split, fold, cfg["folds"])
        self.train = split == "train"
        self.images = []
        for name in self.rows.image:
            bgr = cv2.imread(str(cache_dir(cfg) / f"{name}.png"))
            if bgr is None:
                raise SystemExit(f"{name} is not cached; run preprocess.py first")
            self.images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rgb = augment(self.images[i]) if self.train else self.images[i]
        return to_tensor(rgb), torch.tensor(float(self.rows.label[i]))


def loader(cfg, split, fold, seed=0):
    train = split == "train"
    # Shuffling has its own generator so both groups see the same batch order for a seed.
    return DataLoader(FundusDataset(cfg, split, fold), batch_size=cfg["micro_batch"], shuffle=train,
                      generator=torch.Generator().manual_seed(seed) if train else None,
                      pin_memory=torch.cuda.is_available())
