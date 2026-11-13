# Class conditional conformal prediction for rare ECG diagnoses

Code for an MSc dissertation (COMM514, University of Exeter). A residual network is trained on PTB-XL to detect
44 diagnostic statements. For the 18 rarest, a class conditional conformal layer turns each score into a
prediction set: an automated "yes", an automated "no", or a referral to manual review. The layer is compared
with marginal conformal prediction and with a calibrated probability rule that refers the same number of
records. The same frozen model and rules are then applied to the Georgia dataset.

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | PTB-XL metadata, the 44 statements, selection of the 18 rare statements |
| `src/signals.py` | reading the 100 Hz records into one cached array |
| `src/model.py` | the network (resnet1d_wang) and scoring |
| `src/train.py` | training and the hyperparameter search |
| `src/conformal.py` | the class conditional conformal layer |
| `src/comparators.py` | marginal conformal prediction and the probability rule |
| `src/evaluate.py` | coverage, abstention, selective risk, PR-AUC, MCC, Brier, bootstrap, Spearman, re-splits |
| `src/resample.py` | reading 500 Hz records and converting them to 100 Hz |
| `src/georgia.py` | Georgia records, labels and figures |
| `scripts/` | one script per pipeline step, with Slurm job files for the GPU steps |
| `notebooks/` | five notebooks that walk through the stages |
| `results/` | trained weights, saved scores, fitted rules and result files |

## Install

Python 3.11.

```
python -m venv ecg-env
source ecg-env/bin/activate
pip install -r requirements.txt
```

The GPU steps were run with torch 2.3.0 (CUDA 12.1), numpy 1.26.2, scipy 1.11.4, scikit-learn 1.9.1,
pandas 2.1.3 and optuna 4.9.0. The laptop steps were also run with numpy 2.4, scipy 1.17 and pandas 3.0.

## Data

No raw data is in this repository. Both datasets are public.

- PTB-XL 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
- Georgia, from the PhysioNet/CinC Challenge 2021 training set (the `georgia` folder):
  https://physionet.org/content/challenge-2021/1.0.3/

The notebooks and scripts that only read saved scores need neither download.

## Run order

Run every command from the repository root. Building the cache needs the PTB-XL download. The training,
scoring and conversion jobs (2, 3, 4, 6 and 8) need a GPU and the raw data; their outputs are already in
`results/`.

| Step | Command | Output |
|---|---|---|
| 1 | `python -m src.signals --data-dir <ptbxl> --cache-dir <cache>` | the 100 Hz cache |
| 2 | `sbatch scripts/train.sh` | `results/model.pt` |
| 3 | `sbatch scripts/calibrate.sh` | fold 9 scores and the three fitted rules |
| 4 | `sbatch scripts/score_fold10.sh` | fold 10 scores |
| 5 | `python -m scripts.evaluate_fold10` | `results/fold10_results.json` |
| 6 | `sbatch scripts/conversion_check.sh` | scores of PTB-XL's 500 Hz files |
| 7 | `python -m scripts.conversion_check` | `results/conversion_check.json` |
| 8 | `sbatch scripts/score_georgia.sh` | Georgia scores and labels |
| 9 | `python -m scripts.describe_georgia` | `results/georgia_results.json` |

Steps 5, 7 and 9 run on a laptop in about a minute each. The Slurm files assume the cache in `~/ptbxl_cache`,
the PTB-XL 500 Hz files in `~/ptbxl500`, Georgia in `~/georgia_data` and the environment in `~/ecg-env`.

Fold 10 and Georgia were each scored once, after the rules were fitted on fold 9. Steps 4 and 8 show how
those scores were made.

## Where the results come from

Every table in the report is computed from the files in `results/`.

| Report content | File | Notebook |
|---|---|---|
| The 18 rare statements and their counts | computed from PTB-XL metadata | `01_data_and_targets` |
| Selected training settings | `model.pt` | `02_training` |
| Thresholds, Platt maps and bands | `layer.npz`, `marginal.npz`, `probability_rule.npz` | `03_calibration_and_layer` |
| Fold 10: H1, H2, H3, A4, per statement table, curves, re-splits | `fold10_results.json` | `04_fold10_results` |
| Conversion check | `conversion_check.json` | `05_conversion_and_georgia` |
| Georgia figures | `georgia_results.json` | `05_conversion_and_georgia` |

The conversion check did not pass, so the transfer hypothesis (H4) is not judged. The Georgia figures are
described, not validated.

Seeds are fixed, so the bootstrap, permutation and re-split draws repeat exactly. The result files were written
on the cluster. Another machine gives the same figures to about 15 significant digits, with a few values
differing in the last digit from floating point rounding.
