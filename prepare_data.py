"""Label eyes, balance classes, make patient-level folds, and write splits.csv plus a data audit.

Rule (per eye):
  positive  the eye's keywords contain "hypertensive retinopathy"
  negative  the patient's only label is N and the eye's keywords are exactly "normal fundus"
  excluded  everything else, and any eye with an image-quality note
"""
import hashlib
import re

import numpy as np
import pandas as pd

from common import is_synthetic, load_config, parser, uses_all_eyes
from dataset import CLASSES

DISEASES = list("DGCAHMO")
QUALITY = ("lens dust", "low image quality", "image offset", "photographically invisible",
           "no fundus image", "anterior segment image")


def tokens(text):
    parts = re.split(r"[,，;；、]", str(text).lower())
    return [" ".join(p.split()) for p in parts if p.strip()]


def label_eye(keywords, patient_labels):
    """Return (label or None, reason)."""
    keys = tokens(keywords)
    positive = any("hypertensive retinopathy" in k for k in keys)
    if any(q in k for k in keys for q in QUALITY):
        return None, "low quality, hypertensive" if positive else "low quality, other"
    if positive:
        return 1, "positive"
    only_normal = patient_labels["N"] == 1 and not any(patient_labels[d] for d in DISEASES)
    if keys == ["normal fundus"]:
        return (0, "negative") if only_normal else (None, "normal eye of a patient with disease")
    return None, "other finding"


FINDINGS = {"D": ("diabetic retinopathy", "proliferative retinopathy"), "G": ("glaucoma",),
            "C": ("cataract",), "A": ("macular degeneration",), "H": ("hypertensive",),
            "M": ("myopia", "myopic")}


def eye_diseases(keywords):
    """0/1 for each ODIR-5K class, read from this eye's own keywords (the file labels patients)."""
    keys = [k for k in tokens(keywords) if not any(q in k for q in QUALITY)]
    found = {c: int(any(w in k for k in keys for w in words)) for c, words in FINDINGS.items()}
    known = [w for words in FINDINGS.values() for w in words] + ["normal fundus"]
    found["O"] = int(any(not any(w in k for w in known) for k in keys))
    found["N"] = int(keys == ["normal fundus"])
    return found


def all_eyes_table(eyes, chosen, cfg):
    """Every good-quality eye, for the second experiment's pretraining and extra normal eyes."""
    usable = eyes[(eyes.path != "") & ~eyes.reason.str.startswith("low quality")].copy()
    usable = usable.drop(columns=["label"]).join(
        pd.DataFrame([eye_diseases(k) for k in usable.keywords], index=usable.index))
    usable = usable[usable[CLASSES].any(axis=1)]
    # A patient's other eye follows the patient's fold, so it can never leak into training.
    usable["fold"] = usable.patient_id.map(chosen.groupby("patient_id").fold.first()).fillna(0).astype(int)
    spare = usable.index[(usable.reason == "negative") & ~usable.image.isin(chosen.image)]
    order = np.random.default_rng(cfg["split_seed"] + 1).permutation(len(spare)) + 1
    usable["extra_order"] = pd.Series(order, index=spare).reindex(usable.index).fillna(0).astype(int)
    return usable.reset_index(drop=True)


def find_annotations(raw):
    for pattern in ("full_df.csv", "*.csv", "*.xlsx"):
        for path in sorted(raw.rglob(pattern)):
            df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)
            if {"ID", "Left-Fundus", "Right-Fundus"} <= set(df.columns):
                return path, df
    raise SystemExit(f"No ODIR-5K annotation file found under {raw}. See README, 'Get the dataset'.")


def index_images(raw):
    """Map file name to path, preferring the original photos over Kaggle's resized copies."""
    found = {}
    for path in sorted(raw.rglob("*.jpg"), key=lambda p: "preprocessed" in str(p.parent).lower()):
        found.setdefault(path.name, path)
    return found


def build_eyes(df, images):
    """One row per eye. full_df.csv repeats patients and drops some eyes, so go back to patients."""
    rows = []
    for _, p in df.drop_duplicates("ID").iterrows():
        for side in ("Left", "Right"):
            keywords = p[f"{side}-Diagnostic Keywords"]
            label, reason = label_eye(keywords, p)
            name = p[f"{side}-Fundus"]
            if label is not None and name not in images:
                label, reason = None, "image file missing"
            rows.append(dict(patient_id=p["ID"], eye=side.lower(), image=name, label=label,
                             reason=reason, age=p["Patient Age"], sex=p["Patient Sex"],
                             keywords=keywords, path=str(images.get(name, ""))))
    return pd.DataFrame(rows)


def balance_and_fold(eyes, cfg):
    rng = np.random.default_rng(cfg["split_seed"])
    pos, neg = eyes[eyes.label == 1], eyes[eyes.label == 0]
    if pos.empty or neg.empty:
        raise SystemExit("One class is empty after labelling; check the annotation file.")
    n_neg = min(len(neg), round(len(pos) * cfg["normal_per_positive"]))
    neg = neg.iloc[np.sort(rng.choice(len(neg), n_neg, replace=False))]
    chosen = pd.concat([pos, neg]).astype({"label": int})

    # Every chosen patient has eyes of one class only, so dealing patients out within each
    # class keeps every fold balanced and both eyes of a patient together. Patients with two
    # chosen eyes are dealt first so the folds also hold similar numbers of eyes.
    fold_of = {}
    for _, group in chosen.groupby("label"):
        eyes_per_patient = group.patient_id.value_counts()
        ids = rng.permutation(np.sort(group.patient_id.unique()))
        ids = sorted(ids, key=lambda pid: -eyes_per_patient[pid])
        fold_of.update({pid: i % cfg["folds"] + 1 for i, pid in enumerate(ids)})
    chosen["fold"] = chosen.patient_id.map(fold_of)
    assert (chosen.groupby("patient_id").fold.nunique() == 1).all(), "patient leakage"
    return chosen.sort_values(["fold", "label", "patient_id", "eye"]).reset_index(drop=True)


def audit(eyes, chosen, source, cfg):
    positives = eyes[eyes.label == 1]
    extra = positives.keywords.map(lambda k: len(tokens(k)) > 1).sum()
    suspected = positives.keywords.str.contains("suspected hypertensive", case=False).sum()
    counts = chosen.groupby(["fold", "label"]).agg(
        eyes=("image", "size"), patients=("patient_id", "nunique")).reset_index()
    demo = chosen.groupby("label").agg(
        mean_age=("age", "mean"), female=("sex", lambda s: (s == "Female").mean())).reset_index()
    lines = ["# Data audit", ""]
    if is_synthetic(cfg):
        lines += ["**SYNTHETIC DATA. Not real patients. Do not report these numbers.**", ""]
    lines += [
        f"Annotation file: `{source.name}`", "",
        "## Eyes before balancing", "", "```",
        eyes.reason.value_counts().to_string(), "```", "",
        f"Positive eyes that also carry another finding: {extra}", "",
        f"Positive eyes marked only as suspected: {suspected}", "",
        "## Cross-validation folds (0 = normal, 1 = hypertension)", "", "```",
        counts.to_string(index=False), "```", "",
        "## Age and sex by class", "",
        "A large age gap means a model could score well by reading age instead of hypertension.",
        "", "```", demo.round(2).to_string(index=False), "```", "",
    ]
    return "\n".join(lines)


def main():
    cfg = load_config(parser(__doc__).parse_args())
    source, df = find_annotations(cfg["raw_dir"])
    eyes = build_eyes(df, index_images(cfg["raw_dir"]))
    chosen = balance_and_fold(eyes, cfg)
    cfg["work_dir"].mkdir(parents=True, exist_ok=True)
    # Paths differ between machines, so they stay out of splits.csv and its hash.
    chosen.drop(columns="path").to_csv(cfg["work_dir"] / "splits.csv", index=False, lineterminator="\n")
    sha = hashlib.sha256((cfg["work_dir"] / "splits.csv").read_bytes()).hexdigest()
    if cfg["splits_sha256"] and sha != cfg["splits_sha256"]:
        raise SystemExit("splits.csv differs from the first experiment's, so the results would not be comparable.")
    paths, report = chosen, audit(eyes, chosen, source, cfg)
    if uses_all_eyes(cfg):
        everything = all_eyes_table(eyes, chosen, cfg)
        everything.drop(columns=["path", "keywords"]).to_csv(
            cfg["work_dir"] / "all_eyes.csv", index=False, lineterminator="\n")
        paths = everything
        report += "\n".join(["", "## All good-quality eyes (second experiment)", "", "```",
                             f"eyes {len(everything)}, patients {everything.patient_id.nunique()}",
                             everything[CLASSES].sum().to_string(),
                             f"spare normal eyes {(everything.extra_order > 0).sum()}", "```", ""])
    paths[["image", "path"]].to_csv(cfg["work_dir"] / "image_paths.csv", index=False)
    (cfg["work_dir"] / "data_audit.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
