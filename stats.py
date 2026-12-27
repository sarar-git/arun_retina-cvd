"""Group statistics and independent t-test matching PSPP and SPSS, plus their import files and Fig. 3."""
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from common import GROUPS, is_synthetic, load_config, parser

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PERCENT = ["accuracy", "sensitivity", "specificity", "precision", "f1"]
OUTCOMES = ["accuracy", "auroc", "sensitivity", "specificity", "f1", "brier"]
WARNING = "SYNTHETIC DATA - NOT A RESULT"

SPSS = """* {title}.
* Put the full path to results_for_spss.csv in the FILE line if PSPP or SPSS cannot find it.
GET DATA /TYPE=TXT /FILE='results_for_spss.csv' /DELIMITERS=',' /QUALIFIER='"'
  /ARRANGEMENT=DELIMITED /FIRSTCASE=2 /VARIABLES={variables}.
VARIABLE LABELS accuracy 'Accuracy (%)' auroc 'AUROC' sensitivity 'Sensitivity (%)'
  specificity 'Specificity (%)' f1 'F1 (%)' brier 'Brier score'.
SET FORMAT=F8.4.
VALUE LABELS group 1 'ResNet-50' 2 'ConvNeXt-V2 + ViT fusion'.
T-TEST GROUPS=group(1 2) /VARIABLES={outcomes} /CRITERIA=CI(.95).
GRAPH /BAR(SIMPLE)=MEAN(accuracy) BY group.
"""


def group_statistics(df):
    rows = []
    for outcome in OUTCOMES:
        for group, name in GROUPS.items():
            x = df.loc[df.group == group, outcome]
            rows.append(dict(outcome=outcome, group=name, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                             se_mean=x.std(ddof=1) / np.sqrt(len(x)), variance=x.var(ddof=1),
                             min=x.min(), max=x.max()))
    return pd.DataFrame(rows)


def independent_tests(df):
    """Mean difference is Group 1 minus Group 2, the order SPSS uses for GROUPS=group(1 2)."""
    rows = []
    for outcome in OUTCOMES:
        a, b = (df.loc[df.group == g, outcome].to_numpy() for g in (1, 2))
        levene = stats.levene(a, b, center="mean")  # SPSS centres on the mean
        for equal in (True, False):
            t = stats.ttest_ind(a, b, equal_var=equal)
            low, high = t.confidence_interval(0.95)
            diff = a.mean() - b.mean()
            rows.append(dict(
                outcome=outcome,
                variances="Equal variances assumed" if equal else "Equal variances not assumed",
                levene_f=levene.statistic if equal else np.nan,
                levene_sig=levene.pvalue if equal else np.nan,
                t=t.statistic, df=t.df, sig_2_tailed=t.pvalue, mean_difference=diff,
                se_difference=diff / t.statistic if t.statistic else np.nan,
                ci_lower=low, ci_upper=high))
    return pd.DataFrame(rows)


def corrected_tests(df, folds):
    """Nadeau and Bengio's corrected t-test for repeated cross-validation.

    The runs of a group share eyes, which the ordinary t-test ignores. This test compares the two
    models run by run and widens the variance by the test/training size ratio.
    """
    rows, ratio = [], 1 / (folds - 2)  # one test fold for every (folds - 2) training folds
    for outcome in OUTCOMES:
        wide = df.pivot(index="run", columns="group", values=outcome)
        d = (wide[2] - wide[1]).dropna()
        se = np.sqrt((1 / len(d) + ratio) * d.var(ddof=1))
        t = d.mean() / se if se else np.nan
        half = stats.t.ppf(0.975, len(d) - 1) * se
        rows.append(dict(outcome=outcome, fusion_minus_resnet=d.mean(), t=t, df=len(d) - 1,
                         sig_2_tailed=2 * stats.t.sf(abs(t), len(d) - 1),
                         ci_lower=d.mean() - half, ci_upper=d.mean() + half))
    return pd.DataFrame(rows)


def plot_accuracy(table, path, synthetic):
    acc = table[table.outcome == "accuracy"]
    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=200)
    bars = ax.bar(acc.group, acc["mean"], yerr=acc.sd, width=0.45, capsize=5,
                  color=["#257de0", "#f47230"], error_kw=dict(ecolor="#191919", lw=1.2))
    for bar, mean, sd in zip(bars, acc["mean"], acc.sd):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + sd + 1.5, f"{mean:.2f}%",
                ha="center", color="#191919")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Mean accuracy (%), ±1 SD", color="#666666")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors="#191919")
    ax.grid(axis="y", color="#e5e5e5", lw=0.7)
    ax.set_axisbelow(True)
    if synthetic:
        ax.set_title(WARNING, color="#191919", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    cfg = load_config(parser(__doc__).parse_args())
    out, synthetic = cfg["out_dir"], is_synthetic(cfg)
    df = pd.read_csv(out / "results.csv")
    if df.settings_id.nunique() > 1 or df.duplicated(["group", "run"]).any():
        raise SystemExit("results.csv mixes settings or repeats a run; the t-test would be invalid.")
    if (df.data_source != cfg["data_source"]).any():
        raise SystemExit("results.csv was made from a different data source than this config.")
    sizes = df.groupby("group").size().reindex([1, 2], fill_value=0)
    if sizes.min() < 2:
        raise SystemExit(f"Need at least 2 runs per group, have {sizes.to_dict()}")

    df = df.sort_values(["group", "run"])
    df[PERCENT] *= 100
    groups, tests = group_statistics(df), independent_tests(df)

    export = ["run", "fold", "seed", "group", *OUTCOMES, "precision", "train_minutes", "inference_ms"]
    spss = df[export].copy()
    if synthetic:
        spss["note"] = WARNING
    spss.to_csv(out / "results_for_spss.csv", index=False)
    kinds = " ".join(f"{c} {'F3.0' if c in ('run', 'fold', 'seed', 'group') else 'F12.6'}" for c in export)
    kinds += " note A40" if synthetic else ""
    (out / "analysis.sps").write_text(SPSS.format(
        title=WARNING if synthetic else "Independent samples t-test, 20 runs per group",
        variables=kinds, outcomes=" ".join(OUTCOMES)), encoding="utf-8")
    groups.to_csv(out / "table2_group_statistics.csv", index=False)
    tests.to_csv(out / "table3_independent_t_test.csv", index=False)
    corrected = corrected_tests(df, cfg["folds"])
    corrected.to_csv(out / "corrected_t_test.csv", index=False)
    plot_accuracy(groups, out / "fig3_mean_accuracy.png", synthetic)

    lines = [f"# {WARNING}" if synthetic else "# Values for the paper", ""]
    if sizes.min() < 20:
        lines += [f"**Incomplete: runs per group {sizes.to_dict()}, the paper needs 20.**", ""]
    lines += ["Accuracy, sensitivity, specificity and F1 are percentages.", "", "```",
              groups.round(4).to_string(index=False), "", tests.round(4).to_string(index=False),
              "", "Corrected for runs that share eyes (Nadeau and Bengio):",
              corrected.round(4).to_string(index=False), "```", ""]
    text = "\n".join(lines)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
