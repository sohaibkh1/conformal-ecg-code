import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import model, signals, train

ARMS = ("unweighted", "class_weights", "focal", "oversampling")
# nested cross validation over folds 1 to 8; folds 9 and 10 are never used here
SPLITS = {
    1: {"outer": (1, 2), "inner": 3, "train": (4, 5, 6, 7, 8)},
    2: {"outer": (3, 4), "inner": 5, "train": (1, 2, 6, 7, 8)},
    3: {"outer": (5, 6), "inner": 7, "train": (1, 2, 3, 4, 8)},
    4: {"outer": (7, 8), "inner": 1, "train": (2, 3, 4, 5, 6)},
}
# each arm's own setting; every grid includes the value that switches the arm off
C_K_MAX = 12
GAMMA_MAX, GAMMA_STEP = 5.0, 0.25
R_MAX, R_STEP = 1.0, 0.05
ARM_PARAMETER = {"class_weights": "c_k", "focal": "gamma", "oversampling": "r"}


def sampler_seed(split):
    # the four arms share sampler seeds within a split, so their searches are paired
    return lambda n: 1000 * split + n


def suggest(arm):
    def suggest_arm(trial):
        params = train.suggest_shared(trial)
        if arm == "class_weights":
            params["c_k"] = trial.suggest_int("c_k", 0, C_K_MAX)
        elif arm == "focal":
            params["gamma"] = trial.suggest_float("gamma", 0.0, GAMMA_MAX, step=GAMMA_STEP)
        elif arm == "oversampling":
            params["r"] = trial.suggest_float("r", 0.0, R_MAX, step=R_STEP)
        return params
    return suggest_arm


def cap(params):
    """The class weight cap c = 10^(k / 4), so k = 0 gives exactly 1."""
    return 10.0 ** (params["c_k"] / 4)


def is_off(arm, params):
    if arm == "unweighted":
        return True
    return params[ARM_PARAMETER[arm]] == 0


def positive_weights(y_train, c):
    """min(negatives / positives, c) per statement, from the training rows."""
    y = np.asarray(y_train)
    pos = y.sum(axis=0).astype(np.float64)
    return np.minimum((y.shape[0] - pos) / pos, c)


def focal_loss(logits, targets, gamma):
    """Binary cross entropy weighted by one minus p_t to the power gamma, averaged, with no alpha."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    # one minus p_t, written as -expm1(-bce), stays above zero for confident logits
    one_minus_pt = (-torch.expm1(-bce)).clamp_min(torch.finfo(bce.dtype).tiny)
    return (one_minus_pt ** gamma * bce).mean()


def record_weights(y_train, target_columns, r):
    """Sampling weight (n_max / n_rare)^r per record, n_rare being its rarest target; 1 without a target."""
    y = np.asarray(y_train)[:, target_columns].astype(bool)
    counts = y.sum(axis=0).astype(np.float64)
    carried = np.where(y, counts[None, :], np.inf)
    n_rare = carried.min(axis=1)
    weights = np.ones(len(y), dtype=np.float64)
    has_target = np.isfinite(n_rare)
    weights[has_target] = (counts.max() / n_rare[has_target]) ** r
    return weights


def oversampled_batches(weights):
    def batches(n_records, generator):
        # as many draws per epoch as records, with replacement
        rows = torch.multinomial(torch.as_tensor(weights, dtype=torch.float64), n_records, replacement=True,
                                 generator=generator)
        for i in range(n_records // train.BATCH):
            yield rows[i * train.BATCH:(i + 1) * train.BATCH]
    return batches


def fit_options(arm, y_train, target_columns, device):
    """Turns a trial's settings into the loss and batches its fit uses."""
    def options(params):
        if is_off(arm, params):
            return {}
        if arm == "class_weights":
            w = torch.tensor(positive_weights(y_train, cap(params)), dtype=torch.float32, device=device)
            return {"loss_fn": lambda logits, targets: F.binary_cross_entropy_with_logits(logits, targets, pos_weight=w)}
        if arm == "focal":
            gamma = params["gamma"]
            return {"loss_fn": lambda logits, targets: focal_loss(logits, targets, gamma)}
        return {"batches": oversampled_batches(record_weights(y_train, target_columns, params["r"]))}
    return options


def split_rows(cache, split):
    s = SPLITS[split]
    return (signals.fold_rows(cache, s["outer"]), signals.fold_rows(cache, [s["inner"]]),
            signals.fold_rows(cache, s["train"]))


def run_study(cache, arm, split, device, run_dir=None, n_trials=train.N_TRIALS, epochs=train.EPOCHS,
              seed=train.TRAIN_SEED, trial=None):
    """One arm on one split: search on the inner fold, then score the outer pair with the selected model."""
    # with trial given, that trial's settings are refitted at another seed instead of searching.
    train.set_determinism()
    outer_rows, inner_rows, train_rows = split_rows(cache, split)
    target_columns, target_names = signals.target_columns(cache)
    x_train, y_train, x_inner, y_inner, mean, sd = train.development_data(cache, train_rows, inner_rows, device)
    y_train_np = cache["labels"][train_rows]
    options = fit_options(arm, y_train_np, target_columns, device)
    if trial is None:
        best, trials = train.search(x_train, y_train, x_inner, y_inner, target_columns, sampler_seed(split),
                                    n_trials, epochs, run_dir, suggest(arm), options)
    else:
        params = trial["params"]
        shared = {k: params[k] for k in ("max_lr", "weight_decay", "dropout")}
        best = train.fit(x_train, y_train, x_inner, y_inner, target_columns, epochs=epochs, seed=seed,
                         run_dir=run_dir, **shared, **options(params))
        best.update(params=params, trial=trial["trial"])
        trials = [best]
    net = model.build_model(best["params"]["dropout"]).to(device)
    net.load_state_dict(best["state"])
    outer_scores = model.predict(net, model.standardise(cache["signals"], outer_rows, mean, sd, device))
    rows = np.concatenate([outer_rows, inner_rows])
    oof = {"ecg_id": cache["ecg_id"][rows], "strat_fold": cache["strat_fold"][rows],
           "patient_id": cache["patient_id"][rows],
           "role": np.array(["outer"] * len(outer_rows) + ["inner"] * len(inner_rows)),
           "scores": np.concatenate([outer_scores, best["best_scores"]]).astype(np.float32),
           "labels": cache["labels"][rows], "statements": np.array(cache["label_order"]),
           "targets": np.array(target_names), "trial": best["trial"], "params": json.dumps(best["params"]),
           "best_epoch": best["best_epoch"], "inner_pr_auc": best["best_metric"]}
    return oof, best, trials


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--split", required=True, type=int, choices=sorted(SPLITS))
    parser.add_argument("--run-dir", required=True, help="checkpoints, so a stopped job can continue")
    parser.add_argument("--out", default="results/arms")
    parser.add_argument("--allow-cpu", action="store_true", help="start on the CPU, to check the code runs")
    args = parser.parse_args()
    device = model.gpu_device(args.allow_cpu)
    oof, best, _ = run_study(signals.load_cache(args.cache_dir), args.arm, args.split, device,
                             Path(args.run_dir) / f"{args.arm}_S{args.split}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{args.arm}_S{args.split}.npz", **oof)
    print(f"{args.arm} S{args.split}: trial {best['trial']}, epoch {best['best_epoch']}, "
          f"inner PR-AUC {best['best_metric']:.4f}")


if __name__ == "__main__":
    main()
