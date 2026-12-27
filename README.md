# Retinal hypertension detection: ResNet-50 vs ConvNeXt-V2 + ViT fusion

Prototype for the conference paper. It classifies single-eye fundus photographs from ODIR-5K as
hypertensive retinopathy or normal, trains each model 20 times (5 patient-level folds × 4 random seeds), and exports the results for an
independent samples t-test in GNU PSPP. It is a research prototype and does not diagnose heart disease.

| | Group 1 | Group 2 (proposed) |
|---|---|---|
| Model | ResNet-50 | ConvNeXt-V2-Tiny + ViT-S/16, gated fusion |
| Pretraining | ImageNet-1k | ImageNet-1k |
| Everything else | same images, folds, seeds, optimiser, learning rates and epochs | same |

## Set up (Windows)

```powershell
uv venv --python 3.11 .venv
```
```powershell
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements.txt
```
```powershell
.venv\Scripts\Activate.ps1
```

## Get the dataset

Download [ODIR-5K from Kaggle](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k)
and unzip it into `data/raw`, so that `data/raw/full_df.csv` exists. `data/` is never committed.

## Run

| Step | Command | Output |
|---|---|---|
| 1. Label, balance, make folds | `python prepare_data.py` | `splits.csv`, `data_audit.md` in `data/processed` |
| 2. Crop, CLAHE, resize | `python preprocess.py` | cached images |
| 3. One trial run | `python train.py --group 1 --run 1` | one row in `outputs/odir5k/results.csv` |
| 4. All 40 runs | `python run_all.py` | 40 rows; stop and restart at any time |
| 5. Statistics | `python stats.py` | tables 2 and 3, Fig. 3, `results_for_spss.csv`, `analysis.sps` (runs in GNU PSPP 2.1.3) |
| 6. Heatmaps | `python explain.py --group 2 --run 1` | Fig. 2 candidates, border check, deletion test |
| 7. Demo | `streamlit run app.py` | upload page |

Read `data_audit.md` before training. The class counts go into the paper.

If step 3 has already been run, step 4 keeps that run. If the GPU runs out of memory, lower
`micro_batch` in `config.yaml` and use the same value for all 40 runs. Gradients still accumulate
to a batch of 16, but ResNet-50's batch normalisation sees the smaller batch, so do not mix values.
`run_all.py` and `stats.py` refuse to mix runs made with different settings.

## Test the code without the dataset

```powershell
python -m pytest -q
```

Then run any script with `--config config.smoke.yaml`, starting with `python make_synthetic.py
--config config.smoke.yaml`. It uses drawn images, tiny inputs and no pretrained weights. Its outputs
are stamped as synthetic and kept in separate folders. **Never copy them into the paper.**

## Limits to state in the paper

- The 20 samples per group are 5 folds × 4 seeds. In each run one fold is the test set, the next is
  validation and the other three are training, so every eye is tested once per seed.
- The runs reuse the same patients, so they are not fully independent, as a t-test assumes. Treat the
  p-value as approximate and report the mean difference with its confidence interval.
- 89 of the 193 hypertension eyes also carry another finding, while normal eyes carry none, so part of
  the accuracy may come from detecting those findings.
- Each test fold has about 77 eyes, so accuracy moves in steps of about 1.3 points. Report AUROC too.
- Check the age gap between classes in `data_audit.md`, because a model can partly read age.
