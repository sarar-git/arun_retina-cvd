"""Equal tuning for both models, on validation folds only. Test folds are never loaded here."""
from pathlib import Path

import pandas as pd
import yaml

from common import GROUPS, load_config, parser, require_gpu, settings_id
from jobs import config_args, run_jobs
from pretrain import missing_jobs
from train import add_row, fit

KEYS = ["group", "trial", "seed", "fold"]


def load_trials(path="trials.yaml"):
    trials = yaml.safe_load((Path(__file__).parent / path).read_text(encoding="utf-8"))
    if len(trials["group1"]) != len(trials["group2"]):
        raise SystemExit("Both models must get the same number of trials.")
    return trials


def trial_config(cfg, trials, group, name):
    return {**cfg, f"group{group}": {**trials["base"], **trials[f"group{group}"][name]}}


def run_trial(cfg, trials, group, name, seed, fold):
    require_gpu(cfg)
    cfg = trial_config(cfg, trials, group, name)
    fitted = fit(cfg, group, fold, seed)
    keep = ["val_auroc", "val_brier", "best_epoch", "epochs_run", "train_minutes"]
    row = dict(group=group, trial=name, seed=seed, fold=fold, **{k: fitted[k] for k in keep},
               data_source=cfg["data_source"], settings_id=settings_id(cfg))
    add_row(cfg["out_dir"] / "tuning" / "results.csv", row)
    print(f"  VALIDATION group {group} {name} seed {seed} fold {fold}: AUROC {row['val_auroc']:.4f}", flush=True)


def read_results(cfg, trials):
    path = cfg["out_dir"] / "tuning" / "results.csv"
    if not path.exists():
        return pd.DataFrame(columns=[*KEYS, "val_auroc", "val_brier", "settings_id"])
    table = pd.read_csv(path)
    for (group, name), rows in table.groupby(["group", "trial"]):
        if set(rows.settings_id) != {settings_id(trial_config(cfg, trials, group, name))}:
            raise SystemExit(f"Saved trial {name} used other settings. Move {path} away first.")
    return table


def ranking(table):
    """Mean over folds and seeds. Trials with more seeds come first, then the higher AUROC."""
    out = table.groupby(["group", "trial"]).agg(
        runs=("val_auroc", "size"), val_auroc=("val_auroc", "mean"), sd=("val_auroc", "std"),
        val_brier=("val_brier", "mean")).reset_index()
    return out.sort_values(["group", "runs", "val_auroc"], ascending=[True, False, False])


def jobs_for(cfg, trials, names, seeds, table, options):
    done = set(table[KEYS].itertuples(index=False, name=None))
    count = max(len(n) for n in names.values())
    wanted = [(g, names[g][i], s, f) for s in seeds for i in range(count) for g in (2, 1)
              for f in range(1, cfg["folds"] + 1)]
    return [["tune.py", "--group", str(g), "--trial", n, "--seed", str(s), "--fold", str(f), *options]
            for g, n, s, f in wanted if (g, n, s, f) not in done]


def write_choice(cfg, trials, table):
    folder, rank = cfg["out_dir"] / "tuning", ranking(table)
    best = {g: rank[rank.group == g].iloc[0].trial for g in GROUPS}
    chosen = {f"group{g}": {**trials["base"], **trials[f"group{g}"][best[g]]} for g in GROUPS}
    (folder / "chosen.yaml").write_text(
        "# Chosen on validation AUROC only: "
        + ", ".join(f"{GROUPS[g]} = {best[g]}" for g in GROUPS) + "\n"
        + yaml.safe_dump(chosen, sort_keys=False), encoding="utf-8")
    text = "# Tuning results (VALIDATION folds, not test)\n\n```\n" + rank.round(4).to_string(index=False) + "\n```\n"
    (folder / "ranking.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = parser(__doc__)
    p.add_argument("--group", type=int, choices=[1, 2])
    p.add_argument("--trial")
    p.add_argument("--seed", type=int)
    p.add_argument("--fold", type=int)
    p.add_argument("--trials", default="trials.yaml")
    p.add_argument("--hours", type=float, default=8.0, help="start no new trial after this long")
    args = p.parse_args()
    cfg, trials = load_config(args), load_trials(args.trials)
    if args.trial:
        return run_trial(cfg, trials, args.group, args.trial, args.seed, args.fold)

    require_gpu(cfg)
    run_jobs(missing_jobs({**cfg, "disease_pretrain": True}, config_args(args)))
    options = [*config_args(args), "--trials", args.trials]
    names = {g: list(trials[f"group{g}"]) for g in GROUPS}
    left = run_jobs(jobs_for(cfg, trials, names, [trials["first_seed"]], read_results(cfg, trials), options),
                    args.hours)
    if left:
        raise SystemExit(f"Time is up with {left} trials left. Run again to continue.")
    first = read_results(cfg, trials)
    rank = ranking(first[first.seed == trials["first_seed"]])
    names = {g: list(rank[rank.group == g].trial.head(trials["finalists"])) for g in GROUPS}
    left = run_jobs(jobs_for(cfg, trials, names, trials["extra_seeds"], first, options), args.hours)
    if left:
        raise SystemExit(f"Time is up with {left} trials left. Run again to continue.")
    write_choice(cfg, trials, read_results(cfg, trials))


if __name__ == "__main__":
    main()
