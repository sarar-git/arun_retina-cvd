import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))

from common import GROUP_KEYS, OPTIONS_OFF, fold_and_seed, load_config, require_gpu  # noqa: E402
from dataset import FundusDataset, select_rows  # noqa: E402
from models import build_model, load_disease_weights  # noqa: E402
from prepare_data import all_eyes_table, balance_and_fold, build_eyes, eye_diseases, label_eye  # noqa: E402
from preprocess import crop_fundus, preprocess  # noqa: E402
from stats import OUTCOMES, corrected_tests, group_statistics, independent_tests  # noqa: E402
from train import WeightAverage  # noqa: E402
from tune import load_trials, trial_config  # noqa: E402

NORMAL = dict(N=1, D=0, G=0, C=0, A=0, H=0, M=0, O=0)
HYPER = {**NORMAL, "N": 0, "H": 1}


@pytest.mark.parametrize("keywords, patient, expected", [
    ("hypertensive retinopathy", HYPER, 1),
    ("Hypertensive  Retinopathy，diabetic retinopathy", HYPER, 1),
    ("normal fundus", NORMAL, 0),
    ("normal fundus", HYPER, None),                      # healthy fellow eye of a patient
    ("normal fundus，lens dust", NORMAL, None),
    ("low image quality,hypertensive retinopathy", HYPER, None),
    ("glaucoma", {**NORMAL, "N": 0, "G": 1}, None),
])
def test_label_rule(keywords, patient, expected):
    assert label_eye(keywords, patient)[0] == expected


def fake_patients(n_hyper=40, n_normal=100):
    rows = []
    for pid in range(n_hyper + n_normal):
        flags = HYPER if pid < n_hyper else NORMAL
        words = "hypertensive retinopathy" if pid < n_hyper else "normal fundus"
        row = {"ID": pid, "Patient Age": 50, "Patient Sex": "Male", **flags}
        for side in ("Left", "Right"):
            row[f"{side}-Fundus"] = f"{pid}_{side}.jpg"
            row[f"{side}-Diagnostic Keywords"] = words
        rows += [row, row]  # full_df.csv repeats each patient
    return pd.DataFrame(rows)


def test_folds_are_balanced_repeatable_and_have_no_patient_leakage():
    df = fake_patients()
    images = {n: n for side in ("Left", "Right") for n in df[f"{side}-Fundus"]}
    eyes = build_eyes(df, images)
    assert len(eyes) == 280
    cfg = load_config()
    chosen = balance_and_fold(eyes, cfg)
    assert (chosen.label == 1).sum() == (chosen.label == 0).sum() == 80
    assert chosen.groupby(["fold", "label"]).size().between(14, 18).all()
    pd.testing.assert_frame_equal(chosen, balance_and_fold(eyes, cfg))

    tested = []
    for fold in range(1, 6):
        parts = [set(select_rows(chosen, s, fold, 5).patient_id) for s in ("train", "val", "test")]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        assert set.union(*parts) == set(chosen.patient_id)
        tested += list(select_rows(chosen, "test", fold, 5).image)
    assert sorted(tested) == sorted(chosen.image)  # every eye is tested exactly once per seed


def test_twenty_runs_cover_every_fold_and_seed_once():
    pairs = [fold_and_seed(run, load_config()) for run in range(1, 21)]
    assert sorted(pairs) == [(f, s) for f in range(1, 6) for s in range(1, 5)]


def test_crop_removes_black_surround_and_keeps_background_black():
    img = np.zeros((200, 300, 3), np.uint8)
    yy, xx = np.ogrid[:200, :300]
    img[(yy - 100) ** 2 + (xx - 150) ** 2 < 80 ** 2] = (150, 80, 40)
    assert abs(crop_fundus(img).shape[0] - 159) <= 2
    out = preprocess(img, {**load_config(), "image_size": 64})
    assert out.shape == (64, 64, 3) and out[0, 0].max() == 0 and out[32, 32].max() > 0


def test_fusion_model_matches_the_paper_equations():
    cfg = {**load_config(), "image_size": 64}
    model = build_model(2, cfg, pretrained=False).eval()
    with torch.no_grad():
        logit, alpha = model(torch.randn(2, 3, 64, 64), return_gate=True)
    assert logit.shape == (2,) and alpha.shape == (2, 512)
    assert 0 <= alpha.min() and alpha.max() <= 1
    assert model.head.in_features == 1024


def test_t_test_matches_hand_calculation():
    a, b = np.array([70.0, 72, 74, 76]), np.array([75.0, 77, 79, 81])
    df = pd.DataFrame({"group": [1] * 4 + [2] * 4,
                       **{o: np.concatenate([a, b]) for o in OUTCOMES}})
    stats = group_statistics(df).iloc[0]
    assert stats["mean"] == 73 and stats.sd == pytest.approx(np.sqrt(20 / 3))
    row = independent_tests(df).iloc[0]
    se = np.sqrt(20 / 3 * (1 / 4 + 1 / 4))
    assert row.t == pytest.approx(-5 / se) and row.df == 6
    assert row.se_difference == pytest.approx(se) and row.mean_difference == -5


def test_training_refuses_to_start_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="GPU T4"):
        require_gpu(load_config())
    require_gpu({**load_config(), "allow_cpu": True})


# Second experiment




def test_first_experiment_defaults_are_all_off():
    cfg = load_config()
    assert all(cfg[k] == off for k, off in OPTIONS_OFF.items())


@pytest.mark.parametrize("keywords, expected", [
    ("normal fundus", "N"), ("suspected glaucoma,cataract", "GC"), ("pathological myopia", "M"),
    ("moderate non proliferative retinopathy，hypertensive retinopathy", "DH"),
    ("wet age-related macular degeneration", "A"), ("drusen", "O"), ("drusen,lens dust", "O"),
])
def test_eye_diseases_come_from_the_eyes_own_keywords(keywords, expected):
    assert {c for c, on in eye_diseases(keywords).items() if on} == set(expected)


def test_extra_training_eyes_never_come_from_held_out_patients(tmp_path, monkeypatch):
    df = fake_patients()
    df.loc[df.ID == 139, "Right-Diagnostic Keywords"] = "drusen"
    eyes = build_eyes(df, {n: n for side in ("Left", "Right") for n in df[f"{side}-Fundus"]})
    cfg = {**load_config(), "work_dir": tmp_path, "train_normals_per_positive": 1.25}
    chosen = balance_and_fold(eyes, cfg)
    table = all_eyes_table(eyes, chosen, cfg)
    assert (table.extra_order > 0).sum() == (eyes.label == 0).sum() - 80
    chosen.to_csv(tmp_path / "splits.csv", index=False)
    table.to_csv(tmp_path / "all_eyes.csv", index=False)
    monkeypatch.setattr("dataset.cv2.imread", lambda path: np.zeros((4, 4, 3), np.uint8))
    for fold in range(1, 6):
        rows = {s: FundusDataset(cfg, s, fold).rows for s in ("train", "val", "test", "pretrain")}
        held = set(rows["val"].patient_id) | set(rows["test"].patient_id)
        assert not held & set(rows["train"].patient_id) and not held & set(rows["pretrain"].patient_id)
        train = rows["train"]
        assert (train.label == 0).sum() == round((train.label == 1).sum() * 1.25)
        assert train.image.is_unique and train.label.notna().all()
        plain = FundusDataset({**cfg, "train_normals_per_positive": 0}, "train", fold).rows
        assert list(plain.image) == list(train.image[:len(plain)])


@pytest.mark.parametrize("group", [1, 2])
def test_disease_weights_load_into_the_hypertension_model(group, tmp_path):
    cfg = {**load_config(), "image_size": 64, "branch_loss": 0.3 if group == 2 else 0.0}
    source = build_model(group, {**cfg, "branch_loss": 0.0}, pretrained=False, outputs=8)
    assert source.eval()(torch.randn(2, 3, 64, 64)).shape == (2, 8)
    torch.save({"state": source.state_dict()}, tmp_path / "p.pt")
    target = build_model(group, cfg, pretrained=False)
    load_disease_weights(target, tmp_path / "p.pt")
    name = "backbone.conv1.weight" if group == 1 else "gate.weight"
    assert torch.equal(target.state_dict()[name], source.state_dict()[name])


def test_weight_average_follows_the_weights():
    model = torch.nn.Linear(1, 1, bias=False)
    average = WeightAverage(model, 0.5)
    torch.nn.init.constant_(model.weight, 1.0)
    for _ in range(40):
        average.update(model)
    assert average.model.weight.item() == pytest.approx(1.0, abs=1e-4)


def test_both_models_get_equal_tuning_and_unused_seeds():
    trials = load_trials()
    assert len(trials["group1"]) == len(trials["group2"]) == 8
    final_seeds = {fold_and_seed(r, load_config())[1] for r in range(1, 21)}
    assert not final_seeds & {trials["first_seed"], *trials["extra_seeds"]}
    for group in (1, 2):
        for name in trials[f"group{group}"]:
            assert set(trial_config(load_config(), trials, group, name)[f"group{group}"]) <= GROUP_KEYS


def test_corrected_t_test_is_more_cautious():
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{"run": r, "group": g, **{o: rng.normal(g, 1) for o in OUTCOMES}}
                       for r in range(1, 21) for g in (1, 2)])
    row = corrected_tests(df, 5).iloc[0]
    d = df[df.group == 2].accuracy.to_numpy() - df[df.group == 1].accuracy.to_numpy()
    assert row.t == pytest.approx(d.mean() / np.sqrt((1 / 20 + 1 / 3) * d.var(ddof=1)))
    assert row.sig_2_tailed > independent_tests(df).iloc[0].sig_2_tailed
