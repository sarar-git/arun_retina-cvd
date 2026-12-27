"""One run: train, stop early on validation AUROC, choose the threshold on validation, test once."""
import copy
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from torch.nn.functional import binary_cross_entropy_with_logits

from common import (GROUPS, device, fold_and_seed, group_config, load_config, parser, require_gpu,
                    seed_everything, settings_id)
from dataset import loader
from models import build_model, load_disease_weights


def autocast(dev):
    return torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")


@torch.no_grad()
def predict(model, data, dev):
    model.eval()
    probs, labels = [], []
    for x, y in data:
        with autocast(dev):
            logit = model(x.to(dev))
        probs.append(torch.sigmoid(logit.float()).cpu())
        labels.append(y)
    probs = torch.cat(probs).numpy()
    if not np.isfinite(probs).all():
        raise RuntimeError("Model produced NaN; the run is invalid.")
    return probs, torch.cat(labels).numpy().astype(int)


def youden_threshold(labels, probs):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    return float(min(thresholds[np.argmax(tpr - fpr)], 1.0))


def evaluate(labels, probs, threshold):
    pred = (probs >= threshold).astype(int)
    return dict(
        accuracy=accuracy_score(labels, pred),
        auroc=roc_auc_score(labels, probs),
        sensitivity=recall_score(labels, pred, zero_division=0),
        specificity=recall_score(labels, pred, pos_label=0, zero_division=0),
        precision=precision_score(labels, pred, zero_division=0),
        f1=f1_score(labels, pred, zero_division=0),
        brier=brier_score_loss(labels, probs),
    )


@torch.no_grad()
def inference_ms(model, cfg, dev, repeats=20):
    model.eval()
    x = torch.randn(1, 3, cfg["image_size"], cfg["image_size"], device=dev)
    for i in range(repeats + 5):
        if i == 5:  # the first passes are warm-up
            if dev.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        with autocast(dev):
            model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000


class WeightAverage:
    """Running average of the weights over training steps, to smooth out the last few batches."""

    def __init__(self, model, decay):
        self.model, self.decay, self.steps = copy.deepcopy(model).eval(), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, self.steps / (self.steps + 9))  # follow closely at the start
        for mean, new in zip(self.model.state_dict().values(), model.state_dict().values()):
            if mean.is_floating_point():
                mean.lerp_(new, 1 - decay)
            else:
                mean.copy_(new)


def loss_sum(model, x, y, pos_weight, cfg, dev):
    def bce(logit):
        return binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pos_weight, reduction="sum")

    if not cfg["branch_loss"]:
        with autocast(dev):
            logit = model(x)
        return bce(logit)
    with autocast(dev):
        logit, branches = model(x, return_branches=True)
    return bce(logit) + cfg["branch_loss"] * sum(bce(b) for b in branches)


def train_epoch(model, data, optimiser, schedule, scaler, pos_weight, cfg, dev, average=None):
    model.train()
    accumulate = cfg["batch_size"] // cfg["micro_batch"]
    n, total, seen = len(data.dataset), 0.0, 0
    optimiser.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(data):
        x, y = x.to(dev), y.to(dev)
        # Divide by the true size of this effective batch, which is smaller at the epoch's end.
        batch_start = (i // accumulate) * cfg["batch_size"]
        effective = min(cfg["batch_size"], n - batch_start)
        loss = loss_sum(model, x, y, pos_weight, cfg, dev) / effective
        scaler.scale(loss).backward()
        total += loss.item() * effective
        seen += len(x)
        if (i + 1) % accumulate == 0 or i + 1 == len(data):
            scaler.step(optimiser)
            scale = scaler.get_scale()
            scaler.update()
            if scaler.get_scale() >= scale:  # a lower scale means this step was skipped
                schedule.step()
                if average:
                    average.update(model)
            optimiser.zero_grad(set_to_none=True)
    return total / seen


def make_optimiser(model, n_train, epochs, cfg):
    head = list(model.head_parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    optimiser = torch.optim.AdamW([{"params": body, "lr": cfg["lr"]},
                                   {"params": head, "lr": cfg["head_lr"]}],
                                  weight_decay=cfg["weight_decay"])
    steps = math.ceil(n_train / cfg["batch_size"]) * epochs
    return body, optimiser, torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)


def pretrained_path(cfg, group, fold):
    return cfg["out_dir"] / "pretrained" / f"group{group}_fold{fold}.pt"


def fit(cfg, group, fold, seed):
    """Train one model for one fold. Uses the training and validation folds only."""
    cfg, dev = group_config(cfg, group), device()
    seed_everything(seed)
    model = build_model(group, cfg)
    if cfg["disease_pretrain"]:
        load_disease_weights(model, pretrained_path(cfg, group, fold))
    model = model.to(dev)
    seed_everything(seed)  # same augmentation stream start for both groups

    train, val = (loader(cfg, s, fold, seed) for s in ("train", "val"))
    labels = train.dataset.rows.label
    pos_weight = torch.tensor((labels == 0).sum() / (labels == 1).sum(),
                              dtype=torch.float32, device=dev)

    body, optimiser, schedule = make_optimiser(model, len(train.dataset), cfg["epochs"], cfg)
    average = WeightAverage(model, cfg["ema"]) if cfg["ema"] else None
    judged = average.model if average else model
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")

    best, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        for p in body:
            p.requires_grad_(epoch > cfg["freeze_epochs"])
        loss = train_epoch(model, train, optimiser, schedule, scaler, pos_weight, cfg, dev, average)
        probs, y = predict(judged, val, dev)
        auroc = roc_auc_score(y, probs)
        history.append(dict(epoch=epoch, train_loss=loss, val_auroc=auroc))
        print(f"  group {group} fold {fold} seed {seed} epoch {epoch:02d}  loss {loss:.4f}  val AUROC {auroc:.4f}",
              flush=True)
        if auroc > best:
            best, best_epoch = auroc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in judged.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    train_minutes = (time.perf_counter() - start) / 60

    model.load_state_dict(best_state)
    val_probs, val_y = predict(model, val, dev)
    return dict(model=model, state=best_state, history=history, threshold=youden_threshold(val_y, val_probs),
                val_auroc=best, val_brier=brier_score_loss(val_y, val_probs), best_epoch=best_epoch,
                epochs_run=epoch, train_minutes=train_minutes)


def add_row(path, row):
    """Append one result. The lock lets two GPUs share a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    for _ in range(600):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):
            time.sleep(0.1)
    else:
        raise SystemExit(f"{lock} was left by a stopped run. Delete it and start again.")
    try:
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    finally:
        lock.unlink()


def run_one(cfg, group, run):
    """Train one model, then use its test fold once."""
    require_gpu(cfg)
    fold, seed = fold_and_seed(run, cfg)
    run_id, dev = settings_id(cfg), device()
    fitted = fit(cfg, group, fold, seed)
    model, threshold = fitted["model"], fitted["threshold"]
    test = loader(cfg, "test", fold)
    test_probs, test_y = predict(model, test, dev)
    row = dict(run=run, fold=fold, seed=seed, group=group, model=GROUPS[group],
               **evaluate(test_y, test_probs, threshold),
               threshold=threshold, val_auroc=fitted["val_auroc"], best_epoch=fitted["best_epoch"],
               epochs_run=fitted["epochs_run"], train_minutes=fitted["train_minutes"],
               inference_ms=inference_ms(model, cfg, dev),
               parameters=sum(p.numel() for p in model.parameters()),
               gpu=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
               data_source=cfg["data_source"], settings_id=run_id)

    run_dir = cfg["out_dir"] / "runs" / f"group{group}_run{run:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fitted["history"]).to_csv(run_dir / "history.csv", index=False)
    preds = test.dataset.rows[["patient_id", "eye", "image", "label"]].copy()
    preds["probability"] = test_probs
    preds.to_csv(run_dir / "test_predictions.csv", index=False)
    if cfg["save_checkpoints"]:
        half = {k: v.half() if v.is_floating_point() else v for k, v in fitted["state"].items()}
        torch.save(dict(state=half, group=group, run=run, fold=fold, seed=seed, threshold=threshold,
                        image_size=cfg["image_size"], clahe_clip=cfg["clahe_clip"],
                        clahe_tiles=cfg["clahe_tiles"], data_source=cfg["data_source"],
                        settings_id=run_id), run_dir / "model.pt")

    add_row(cfg["out_dir"] / "results.csv", row)
    return row


def main():
    p = parser(__doc__)
    p.add_argument("--group", type=int, choices=[1, 2], required=True)
    p.add_argument("--run", type=int, default=1, help="1-20; sets the fold and seed")
    args = p.parse_args()
    row = run_one(load_config(args), args.group, args.run)
    print("\n".join(f"{k:>14}: {v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
