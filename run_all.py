"""Run every fold and seed for both groups. Finished runs are skipped, so it can be stopped and resumed."""
import pandas as pd
import torch

from common import load_config, parser, require_gpu, settings_id
from jobs import config_args, run_jobs
from pretrain import missing_jobs
from train import run_one


def main():
    args = parser(__doc__).parse_args()
    cfg, options = load_config(args), config_args(args)
    require_gpu(cfg)
    current, results = settings_id(cfg), cfg["out_dir"] / "results.csv"
    done = set()
    if results.exists():
        old = pd.read_csv(results)
        if (old.settings_id != current).any():
            raise SystemExit(
                f"{results} holds runs made with different settings or a different split.\n"
                "Mixing them would make the t-test invalid. Move that file away, or restore "
                "the earlier settings.")
        done = set(zip(old.group, old.run))
    todo = [(g, r) for r in range(1, cfg["runs"] + 1) for g in (1, 2) if (g, r) not in done]
    print(f"{len(done)} runs already finished, {len(todo)} to go")
    run_jobs(missing_jobs(cfg, options))
    if torch.cuda.device_count() > 1:
        run_jobs([["train.py", "--group", str(g), "--run", str(r), *options] for g, r in todo])
        return
    for i, (group, run) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] group {group}, run {run}", flush=True)
        row = run_one(cfg, group, run)
        print(f"  test accuracy {row['accuracy']:.4f}  AUROC {row['auroc']:.4f}  "
              f"({row['train_minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
