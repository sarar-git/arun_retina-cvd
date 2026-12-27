import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))

from common import fold_and_seed, load_config, require_gpu  # noqa: E402
from dataset import select_rows  # noqa: E402
from models import build_model  # noqa: E402
from prepare_data import balance_and_fold, build_eyes, label_eye  # noqa: E402
from preprocess import crop_fundus, preprocess  # noqa: E402
from stats import OUTCOMES, group_statistics, independent_tests  # noqa: E402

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
