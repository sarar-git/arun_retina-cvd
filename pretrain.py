"""Pretrain one model on all ODIR-5K disease labels, without the fold's validation and test patients."""
import torch

from common import device, group_config, load_config, parser, require_gpu, seed_everything
from dataset import CLASSES, loader
from models import build_model
from train import make_optimiser, pretrained_path, train_epoch


def pretrain(cfg, group, fold):
    path = pretrained_path(cfg, group, fold)
    if path.exists():
        return
    require_gpu(cfg)
    # Both models use the shared settings here, so neither gets a tuned pretraining.
    cfg, dev, seed = {**cfg, "branch_loss": 0.0}, device(), 1000 + fold
    seed_everything(seed)
    model = build_model(group, cfg, outputs=len(CLASSES)).to(dev)
    seed_everything(seed)
    data = loader(cfg, "pretrain", fold, seed)
    positives = data.dataset.targets.sum(0).clamp(min=1)
    pos_weight = ((len(data.dataset) - positives) / positives).clamp(max=10).to(dev)
    _, optimiser, schedule = make_optimiser(model, len(data.dataset), cfg["pretrain_epochs"], cfg)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    for epoch in range(1, cfg["pretrain_epochs"] + 1):
        loss = train_epoch(model, data, optimiser, schedule, scaler, pos_weight, cfg, dev)
        print(f"  pretrain group {group} fold {fold} epoch {epoch}  loss {loss:.4f}  "
              f"({len(data.dataset)} eyes)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise SystemExit("Pretraining produced invalid weights.")
    partial = path.with_suffix(".tmp")
    torch.save(dict(state=state, group=group, fold=fold), partial)
    partial.replace(path)


def missing_jobs(cfg, options):
    return [["pretrain.py", "--group", str(g), "--fold", str(f), *options]
            for f in range(1, cfg["folds"] + 1) for g in (2, 1)
            if group_config(cfg, g)["disease_pretrain"] and not pretrained_path(cfg, g, f).exists()]


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--group", type=int, choices=[1, 2], required=True)
    p.add_argument("--fold", type=int, required=True)
    args = p.parse_args()
    pretrain(load_config(args), args.group, args.fold)
