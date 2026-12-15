# Class conditional conformal prediction for rare ECG diagnoses

Code for an MSc dissertation (COMM514, University of Exeter). A residual network is trained on PTB-XL to detect
44 diagnostic statements. For the 18 rarest, a class conditional conformal layer turns each score into a
prediction set: an automated "yes", an automated "no", or a referral to manual review. The layer is compared
with marginal conformal prediction and with a calibrated probability rule that refers the same number of
records. The same frozen model and rules are then applied to the Georgia dataset.

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | PTB-XL metadata, the 44 statements, selection of the 18 rare statements, the likelihood each label is listed with |
| `src/signals.py` | reading the 100 Hz records into one cached array |
| `src/model.py` | the networks (resnet1d_wang, used; xresnet1d101, compared for speed), ported from the PTB-XL benchmark's code, and scoring |
| `src/train.py` | training as the benchmark and fastai do it, the baseline fit and the hyperparameter search |
| `src/arms.py` | the four training arms and the nested cross validation over folds 1 to 8 |
| `src/compare.py` | the comparison of the four arms, and the MCC margin under other placements of each threshold |
| `src/conformal.py` | the class conditional conformal layer |
| `src/comparators.py` | marginal conformal prediction and the probability rule |
| `src/evaluate.py` | coverage, abstention, selective risk, PR-AUC, MCC, Brier, bootstrap, Spearman, re-splits, the band premise and the further analyses |
| `src/external.py` | choosing the external dataset: code mapping, screening, prevalence, Georgia header facts |
| `src/resample.py` | reading 500 Hz records and converting them to 100 Hz |
| `src/diagnosis.py` | why the conversion check met only one of its two marks: headers, downsampling methods, gain and lag |
| `src/georgia.py` | Georgia records, labels and figures |
| `src/posthoc.py` | analyses made after the results: the rules at the layer's workload; other band shapes; pooled counts; the conversion's 1.25 ms offset; coverage by sex and age; the set each rare positive gets; fold 10's positives ranked among fold 9's; thresholds set by one positive; repeated score rows |
| `src/other_methods.py` | three methods from other papers, run on the saved scores after the results: clustered calibration, interpolated thresholds and an exact binomial bound |
| `scripts/` | one script per pipeline step, with Slurm job files for the GPU steps, and the figures |
| `notebooks/` | five notebooks that walk through the stages |
| `tests/` | tests of the comparators on synthetic data, and of the core: the conformal rank and thresholds, the set codes, the target rule, the patient draw and the header reader |
| `extra/` | checks of the computing set up only: GPU timing, stopping and continuing a fit, the shared sampler seed, the cluster environment. No reported result comes from this folder |
| `reference/` | the PhysioNet Challenge 2021 code tables, used to map the statements to Georgia |
| `results/` | trained weights, saved scores, fitted rules and result files |
| `figures/` | the 16 figures as PDF and PNG, with their captions, as step 25 draws them |

## Install

Python 3.11.

```
python -m venv ecg-env
source ecg-env/bin/activate
pip install -r requirements.txt
```

On Windows the second line is `ecg-env\Scripts\activate`.

The GPU steps were run with torch 2.3.0 (CUDA 12.1), numpy 1.26.2, scipy 1.11.4, scikit-learn 1.9.1,
pandas 2.1.3 and optuna 4.9.0. `requirements.txt` pins the versions the laptop steps, the notebooks and the
figures were run with, on Python 3.11.0.
`extra/setup_env.sh` builds the cluster environment.

## Data

No raw data is in this repository. Both datasets are public.

- PTB-XL 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/
- Georgia, from the PhysioNet/CinC Challenge 2021 training set (the `georgia` folder):
  https://physionet.org/content/challenge-2021/1.0.3/

The notebooks and scripts that only read saved scores need neither download.

The 18 rare statements are those with at most 500 records and at least nine positives in fold 9, the
calibration fold (`src/data.py`). The rule also asks for nine positives in fold 10 so that each can be judged
there; without that clause the same 18 are chosen.

## Run order

Run every command from the repository root. Steps marked GPU need a GPU and the raw data; their outputs are
already in `results/`. Steps 1, 2, 14, 18, 19 and 23 to 25 run on a laptop but read the raw data or the cache.
The rest run on a laptop from `results/` alone. A GPU step stops when no GPU is found; `--allow-cpu` lets it
start on the CPU to check the code runs, but a full step needs a GPU.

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
| 19 | `python -m scripts.groups --data-dir <ptbxl>` | `results/groups.json` |
| 20 | `python -m scripts.other_methods` | `results/other_methods.json` |
| 21 | `python -m scripts.marginal_sets` | `results/marginal_sets.json` |
| 22 | `python -m scripts.arm_differences` | `results/arm_differences.json` |
| 23 | `python -m scripts.describe --data-dir <ptbxl>` | `results/description.json` |
| 24 | `python -m scripts.posthoc_checks --data-dir <ptbxl>` | `results/posthoc_checks.json` |
| 25 | `python -m scripts.figures --cache-dir <cache>` | the 16 figures and their captions, in `figures/` (already there) |

Also from the laptop: `python -m scripts.validate_conformal` checks the layer's coverage on synthetic data,
`python -m tests.test_comparators` tests the comparators, `python -m tests.test_core` tests the core (it also
runs under pytest), and `scripts/band_simulation.py` and
`scripts/downsampling_simulation.py` are two small simulations. The Slurm files assume the cache in
`~/ptbxl_cache`, the PTB-XL 500 Hz files in `~/ptbxl500`, Georgia in `~/georgia_data` and the environment in
`~/ecg-env`. A stopped GPU job continues from its last finished epoch when it is submitted again.

Steps 5 and 6 depend on each other. Step 5 ranks the arms first, before `results/arms/seeds.json` exists, and
leaves out the seed spread; step 6 refits the top two arms with other seeds; step 5 is then run again to add the
spread. `results/arms/trials.json` gathers each trial's `result.pt` from the run folders of steps 4 and 7: its
settings, best inner PR-AUC, best epoch and history.

Fold 10's 100 Hz records and Georgia were each scored once, after the rules were fitted on fold 9. Steps 9
and 15 show how. H1 to H3 and A4 were judged once on those scores; the re-splits, the curves and steps 17 to 24
reuse the saved scores, and the conversion check scores fold 10's 500 Hz files.

Steps 17 to 24 were added after the fold 10 and conversion results were known. They describe and judge
nothing. Step 18 reads fold 9 only and runs the model on the CPU, comparing each version of the input with
the 100 Hz files scored on the same machine; it takes about six minutes. Steps 19, 23 and 24 read PTB-XL's
metadata, for each record's sex and age, for the counts the report quotes and for the likelihood each label
is listed with. Step 20 takes about two minutes
and step 22 about twenty minutes.

## What counts as covered

A rare positive counts as covered unless its set is {no}: an automatic yes, a referral {yes, no} and an empty
set all count. H1, H3 and A4 use this measure; H2 uses "yes in the set", the usual conformal coverage. The two
agree for the layer (0.9350 on fold 10). For the marginal rule they are 0.8028 and 0.0032, and H1's verdict uses
the first (`results/fold10_results.json`, keys `H1` and `macro`).

## Where the results come from

Every table and figure in the report is computed from the files in `results/`; the figures are also in
`figures/`.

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
| After the results: coverage by sex and by age group | `groups.json` | |
| After the results: clustered calibration, interpolated thresholds and the binomial bound | `other_methods.json` | |
| After the results: the sets the marginal rule gives the rare positives | `marginal_sets.json` | |
| Each arm against the unweighted arm, pooled and split by split | `arm_differences.json` | |
| Counts, network sizes, AUROC over the 44, Platt slopes, the layer's grid, fold 10 over Georgia's six, prevalence ratios | `description.json` | |
| After the results: fold 10's positives among fold 9's, thresholds set by one positive, rho without LPFB and ISCAS and the share they flag alone, likelihoods of the missed positives, Georgia's repeated scores, the conversion on fold 10 alone, the selection's MCC margins | `posthoc_checks.json` | |

The conversion check did not pass, so the transfer hypothesis (H4) is not judged. The Georgia figures are
described, not validated.

Step 12's job first runs a negative control on fold 9 (`--control`): the 500 Hz files with their amplitude
multiplied by ten. Its output files stayed on the cluster and are not in `results/`. The job's log gives the
macro coverage change over the six as -73693/170170 (-0.4331), and the same command run on a laptop's CPU gives
the same figure.

The baseline prediction files come from a rerun on the cluster's A100 card. The original baseline ran on a
different GPU and its prediction files were not kept; it gave a fold 8 macro AUROC of 0.9431 over the 44
statements, and this rerun gives 0.9482. Training on a different card does not repeat to the last digit.

Seeds are fixed, so the bootstrap, permutation and re-split draws repeat exactly. The result files were written
on the cluster. Another machine gives the same figures to about 12 significant digits, with a few values
differing in the last digit from floating point rounding.

The figures use the Segoe UI font where it is installed, as on the Windows laptop that drew the report's
figures. Elsewhere matplotlib falls back to DejaVu Sans, so the figures hold the same content in another
typeface.

## Hardware and run times

The GPU steps ran on the university's cluster (ISCA), each on one slice of an NVIDIA A100 80GB PCIe card
(MIG 1g.10gb), with CUDA 12.1 and cuDNN 8.9.2. Run times from the job records:

| Step | Run time |
|---|---|
| 4 | 41 to 45 minutes for each of the 16 studies, which ran side by side |
| 6 | 25 minutes for the 12 fits |
| 7 | 54 minutes for the 20 trials |
| 8 | about 2 minutes |
| 3, 9, 12, 15 | not recorded |

The laptop steps ran on a Windows laptop's CPU; the times given above for steps 18, 20 and 22 are from it.

## Sources

- The two networks are PyTorch ports of the PTB-XL benchmark's code (Strodthoff et al. 2021,
  https://github.com/helme/ecg_ptbxl_benchmarking, commit cdbf4e66), and training follows that code and
  fastai 1.0.61, which it pins. The first lines of `src/model.py` and `src/train.py` say which parts.
- `src/other_methods.py` runs clustered calibration (Ding, Angelopoulos, Bates, Jordan and Tibshirani 2023) and
  interpolated thresholds (Ding, Fermanian and Salmon 2026) on this project's scores, with the kind of
  guarantee El Allam and Hamlich give.
- `reference/` holds the PhysioNet Challenge 2021 code tables.
- Data: PTB-XL 1.0.3 (Wagner et al. 2020) and the Georgia set of the PhysioNet/CinC Challenge 2021.

## Licences

The code is under the GNU General Public License v3.0 (`LICENSE`), the licence of the PTB-XL benchmark code it
ports. PTB-XL 1.0.3 and the Challenge 2021 data are under the Creative Commons Attribution 4.0 International
licence. `results/` holds scores, labels and record ids derived from them, and no signals.

## Use of AI

This code was written with help from AI tools. I used them in line with the University of Exeter's rules on
using AI in assessed work.

## Repository

The code is also on GitHub: https://github.com/sohaibkh1/conformal-ecg-code
