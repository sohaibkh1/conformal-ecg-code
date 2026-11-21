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
| `src/model.py` | the networks (resnet1d_wang, used; xresnet1d101, compared for speed) and scoring |
| `src/train.py` | training, the baseline fit and the hyperparameter search |
| `src/arms.py` | the four training arms and the nested cross validation over folds 1 to 8 |
| `src/compare.py` | the comparison of the four arms |
| `src/conformal.py` | the class conditional conformal layer |
| `src/comparators.py` | marginal conformal prediction and the probability rule |
| `src/evaluate.py` | coverage, abstention, selective risk, PR-AUC, MCC, Brier, bootstrap, Spearman, re-splits, the band premise and the further analyses |
| `src/external.py` | choosing the external dataset: code mapping, screening, prevalence, Georgia header facts |
| `src/resample.py` | reading 500 Hz records and converting them to 100 Hz |
| `src/diagnosis.py` | why the conversion check failed: headers, downsampling methods, gain and lag |
| `src/georgia.py` | Georgia records, labels and figures |
| `src/posthoc.py` | analyses made after the results: the rules at the layer's workload, other band shapes, pooled counts, and the conversion's 1.25 ms offset |
| `scripts/` | one script per pipeline step, with Slurm job files for the GPU steps, and the figures |
| `notebooks/` | five notebooks that walk through the stages |
| `tests/` | tests of the comparators on synthetic data |
| `extra/` | checks of the computing set up only: GPU timing, stopping and continuing a fit, the shared sampler seed, the cluster environment. No reported result comes from this folder |
| `reference/` | the PhysioNet Challenge 2021 code tables, used to map the statements to Georgia |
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
`extra/setup_env.sh` builds the cluster environment.

## Data

No raw data is in this repository. Both datasets are public.

- PTB-XL 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
- Georgia, from the PhysioNet/CinC Challenge 2021 training set (the `georgia` folder):
  https://physionet.org/content/challenge-2021/1.0.3/

The notebooks and scripts that only read saved scores need neither download.

## Run order

Run every command from the repository root. Steps marked GPU need a GPU and the raw data; their outputs are
already in `results/`. The others run on a laptop from `results/`. A GPU step stops when no GPU is found;
the training steps take `--allow-cpu` for a short test on the CPU.

| Step | Command | Output |
|---|---|---|
| 1 | `python -m src.signals --data-dir <ptbxl> --cache-dir <cache>` | the 100 Hz cache |
| 2 | `python -m scripts.external_datasets --data-dir <ptbxl>` | the code mapping and the choice of Georgia |
| 3, GPU | `sbatch scripts/baseline.sh`, then `python -m scripts.check_baseline` | the baseline's fold 8 AUROC |
| 4, GPU | `sbatch scripts/arms.sh` | `results/arms/`, out of fold scores of the four arms |
| 5 | `python -m scripts.compare_arms` | `results/arm_comparison.json` |
| 6, GPU | `sbatch scripts/seed_check.sh` | `results/arms/seeds.json` |
| 7, GPU | `sbatch scripts/train.sh` | `results/model.pt`, the unweighted arm's final search |
| 8, GPU | `sbatch scripts/calibrate.sh` | fold 9 scores, the three fitted rules, `results/calibration_report.json` |
| 9, GPU | `sbatch scripts/score_fold10.sh` | fold 10 scores |
| 10 | `python -m scripts.evaluate_fold10` | `results/fold10_results.json` |
| 11 | `python -m scripts.further_analyses` | `results/further_analyses.json` |
| 12, GPU | `sbatch scripts/conversion_check.sh` | scores of PTB-XL's 500 Hz files |
| 13 | `python -m scripts.conversion_check` | `results/conversion_check.json` |
| 14 | `python -m scripts.diagnose_conversion --cache-dir <cache> --ptbxl <ptbxl>` | `results/conversion_diagnosis.json` |
| 15, GPU | `sbatch scripts/score_georgia.sh` | Georgia scores and labels |
| 16 | `python -m scripts.describe_georgia` | `results/georgia_results.json` |
| 17 | `python -m scripts.posthoc_fold10` | `results/posthoc_fold10.json` |
| 18 | `python -m scripts.posthoc_offset --cache-dir <cache> --ptbxl <ptbxl>` | `results/posthoc_offset.json` |
| 19 | `python -m scripts.figures --cache-dir <cache>` | the 15 figures and their captions, in `figures/` |

Also from the laptop: `python -m scripts.validate_conformal` checks the layer's coverage on synthetic data,
`python -m tests.test_comparators` tests the comparators, and `scripts/band_simulation.py` and
`scripts/downsampling_simulation.py` are two small simulations. The Slurm files assume the cache in
`~/ptbxl_cache`, the PTB-XL 500 Hz files in `~/ptbxl500`, Georgia in `~/georgia_data` and the environment in
`~/ecg-env`. A stopped GPU job continues from its last finished epoch when it is submitted again.

Fold 10 and Georgia were each scored once, after the rules were fitted on fold 9. Steps 9 and 15 show how
those scores were made.

Steps 17 and 18 were added after the fold 10 and conversion results were known. They describe and judge
nothing. Step 18 reads fold 9 only and runs the model on the CPU, comparing each version of the input with
the 100 Hz files scored on the same machine; it takes about six minutes.

## Where the results come from

Every table and figure in the report is computed from the files in `results/`.

| Report content | File | Notebook |
|---|---|---|
| The 18 rare statements and their counts | computed from PTB-XL metadata | `01_data_and_targets` |
| The baseline network on fold 8 | `baseline_resnet1d_wang_*.npz` | |
| The four arms, the bootstrap, MCC, the seed check | `arm_comparison.json`, `arms/` | `02_training` |
| Selected training settings | `model.pt` | `02_training` |
| Thresholds, Platt maps, bands, the fold 9 report | `layer.npz`, `marginal.npz`, `probability_rule.npz`, `calibration_report.json` | `03_calibration_and_layer` |
| Fold 10: H1, H2, H3, A4, per statement table, curves, re-splits, band premise | `fold10_results.json` | `04_fold10_results` |
| Further fold 10 and Georgia analyses | `further_analyses.json` | |
| Conversion check and its diagnosis | `conversion_check.json`, `conversion_diagnosis.json` | `05_conversion_and_georgia` |
| Georgia figures | `georgia_results.json` | `05_conversion_and_georgia` |
| After the results: rules at the layer's workload, band shapes, pooled counts, Figure 10's readings | `posthoc_fold10.json` | |
| After the results: the conversion's 1.25 ms offset and its share of the changed sets | `posthoc_offset.json` | |

The conversion check did not pass, so the transfer hypothesis (H4) is not judged. The Georgia figures are
described, not validated.

The baseline prediction files come from a rerun on the cluster's A100 card. The original baseline ran on a
different GPU and its prediction files were not kept; it gave a fold 8 macro AUROC of 0.9431 over the 44
statements, and this rerun gives 0.9482. Training on a different card does not repeat to the last digit.

Seeds are fixed, so the bootstrap, permutation and re-split draws repeat exactly. The result files were written
on the cluster. Another machine gives the same figures to about 15 significant digits, with a few values
differing in the last digit from floating point rounding.
