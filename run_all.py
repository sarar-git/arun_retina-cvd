"""Run every seed for both groups. Finished runs are skipped, so it can be stopped and resumed."""
import pandas as pd

from common import load_config, parser, settings_id
from train import run_one


def main():
    cfg = load_config(parser(__doc__).parse_args())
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
    todo = [(g, s) for s in cfg["seeds"] for g in (1, 2) if (g, s) not in done]
    print(f"{len(done)} runs already finished, {len(todo)} to go")
    for i, (group, seed) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] group {group}, seed {seed}", flush=True)
        row = run_one(cfg, group, seed)
        print(f"  test accuracy {row['accuracy']:.4f}  AUROC {row['auroc']:.4f}  "
              f"({row['train_minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
