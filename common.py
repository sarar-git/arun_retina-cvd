"""Config loading, seeding and small helpers shared by every script."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

# Keep downloaded ImageNet weights inside the project. Must run before timm is imported.
CACHE = Path(__file__).parent / ".cache"
os.environ.setdefault("HF_HOME", str(CACHE / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))

GROUPS = {1: "ResNet-50", 2: "ConvNeXt-V2 + ViT fusion"}

# Settings that must be identical across all runs for the comparison to be valid.
FAIRNESS_KEYS = [
    "data_source", "image_size", "clahe_clip", "clahe_tiles", "pretrained", "epochs",
    "patience", "batch_size", "micro_batch", "lr", "head_lr", "weight_decay",
]


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", action="append", default=[],
                   help="extra YAML applied on top of config.yaml (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override one config value, e.g. --set micro_batch=4")
    return p


def load_config(args=None):
    root = Path(__file__).parent
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    layers = [yaml.safe_load(Path(p).read_text(encoding="utf-8"))
              for p in getattr(args, "config", [])]
    for item in getattr(args, "set", []):
        key, _, value = item.partition("=")
        layers.append({key: yaml.safe_load(value)})
    for layer in layers:
        unknown = set(layer) - set(cfg)
        if unknown:
            raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(layer)
    if cfg["batch_size"] % cfg["micro_batch"]:
        raise SystemExit("batch_size must be a multiple of micro_batch")
    for key in ("raw_dir", "work_dir", "out_dir"):
        path = Path(cfg[key])
        cfg[key] = path if path.is_absolute() else root / path
    return cfg


def settings_id(cfg):
    """Short hash of the training settings plus the exact split file."""
    payload = json.dumps({k: cfg[k] for k in FAIRNESS_KEYS}, sort_keys=True).encode()
    payload += (cfg["work_dir"] / "splits.csv").read_bytes()
    return hashlib.sha256(payload).hexdigest()[:10]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fold_and_seed(run, cfg):
    """Run 1..folds use seed 1 on each fold in turn, the next block uses seed 2, and so on."""
    return (run - 1) % cfg["folds"] + 1, (run - 1) // cfg["folds"] + 1


def require_gpu(cfg):
    """Stop instead of silently training for days on a CPU."""
    if not torch.cuda.is_available() and not cfg["allow_cpu"]:
        raise SystemExit(
            "No NVIDIA GPU found, so training was not started.\n"
            "On Kaggle: Settings > Accelerator > GPU T4 (a TPU does not work with this code).\n"
            "To train on the CPU anyway, add --set allow_cpu=true")


def is_synthetic(cfg):
    return cfg["data_source"] != "odir5k"
