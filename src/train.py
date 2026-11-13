import os
# deterministic GPU arithmetic needs this before CUDA starts
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from . import model, signals

TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7)
SELECTION_FOLD = 8
BATCH = 128
EPOCHS = 50
BETAS = (0.9, 0.99)
# one cycle schedule as in fastai, which the PTB-XL benchmark uses
START_DIVISOR = 25.0
FINAL_DIVISOR = START_DIVISOR * 1e4
WARMUP_SHARE = 0.3
MOMENTUM = (0.95, 0.85)

N_TRIALS = 20
TRAIN_SEED = 0
SAMPLER_SEED = 20261030
LEARNING_RATE_RANGE = (1e-3, 3e-2)
WEIGHT_DECAY_RANGE = (1e-4, 1e-1)
DROPOUT_RANGE = (0.1, 0.7)


def fit_standardiser(signal_array, rows, chunk=1000):
    """One mean and one population SD over every value of the training rows, leads pooled."""
    total, n = 0.0, 0
    for i in range(0, len(rows), chunk):
        block = np.asarray(signal_array[rows[i:i + chunk]], dtype=np.float64)
        total += block.sum()
        n += block.size
    mean = total / n
    squares = 0.0
    for i in range(0, len(rows), chunk):
        block = np.asarray(signal_array[rows[i:i + chunk]], dtype=np.float64)
        squares += ((block - mean) ** 2).sum()
    return float(mean), float(math.sqrt(squares / n))


def train_batches(n_records, generator):
    # shuffled, last partial batch dropped
    order = torch.randperm(n_records, generator=generator)
    for i in range(n_records // BATCH):
        yield order[i * BATCH:(i + 1) * BATCH]


def random_crops(x, rows, generator):
    """One random 2.5 s window per record."""
    starts = torch.randint(0, model.RECORD_LENGTH - model.WINDOW, (len(rows),), generator=generator)
    offsets = (starts[:, None] + torch.arange(model.WINDOW)).to(x.device)
    records = x[rows.to(x.device)]
    return torch.gather(records, 2, offsets[:, None, :].expand(-1, records.shape[1], -1))


def cosine(start, end, share):
    return end + (start - end) / 2 * (math.cos(math.pi * share) + 1)


def one_cycle(step, total_steps, max_lr):
    """Learning rate and beta1 for one step: cosine warm up, then cosine decay."""
    warmup = int(total_steps * WARMUP_SHARE)
    if step <= warmup:
        share = step / warmup if warmup else 1.0
        return cosine(max_lr / START_DIVISOR, max_lr, share), cosine(MOMENTUM[0], MOMENTUM[1], share)
    share = (step - warmup) / (total_steps - warmup)
    return cosine(max_lr, max_lr / FINAL_DIVISOR, share), cosine(MOMENTUM[1], MOMENTUM[0], share)


def macro_pr_auc(y, scores, columns):
    return float(np.mean([average_precision_score(y[:, c], scores[:, c]) for c in columns]))


def set_determinism():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def fit(x_train, y_train, x_val, y_val, target_columns, max_lr, weight_decay, dropout,
        epochs=EPOCHS, seed=TRAIN_SEED):
    """Train with plain binary cross entropy and keep the epoch with the best validation PR-AUC."""
    device = x_train.device
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = model.build_model(dropout).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=max_lr / START_DIVISOR, betas=BETAS,
                                  weight_decay=weight_decay)
    n_train = x_train.shape[0]
    total_steps = (n_train // BATCH) * epochs
    step, best_metric, best_epoch, best_state, history = 0, -1.0, -1, None, []
    for epoch in range(epochs):
        net.train()
        for rows in train_batches(n_train, generator):
            lr, beta1 = one_cycle(step, total_steps, max_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
                group["betas"] = (beta1, group["betas"][1])
            loss = F.binary_cross_entropy_with_logits(net(random_crops(x_train, rows, generator)),
                                                      y_train[rows.to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        scores = model.predict(net, x_val)
        metric = macro_pr_auc(y_val, scores, target_columns)
        history.append(metric)
        # ties keep the earlier epoch
        if metric > best_metric:
            best_metric, best_epoch = metric, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"  epoch {epoch + 1:2d}/{epochs}  PR-AUC {metric:.4f}", flush=True)
    return {"state": best_state, "best_epoch": best_epoch, "best_metric": best_metric, "history": history}


def search(cache, device, n_trials=N_TRIALS, epochs=EPOCHS):
    """Tune learning rate, weight decay and dropout on fold 8, training on folds 1 to 7."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    set_determinism()
    train_rows = signals.fold_rows(cache, TRAIN_FOLDS)
    val_rows = signals.fold_rows(cache, [SELECTION_FOLD])
    target_columns, _ = signals.target_columns(cache)
    mean, sd = fit_standardiser(cache["signals"], train_rows)
    x_train = model.standardise(cache["signals"], train_rows, mean, sd, device)
    y_train = torch.from_numpy(cache["labels"][train_rows].astype(np.float32)).to(device)
    x_val = model.standardise(cache["signals"], val_rows, mean, sd, device)
    y_val = cache["labels"][val_rows]

    study = optuna.create_study(direction="maximize")
    best = None
    for n in range(n_trials):
        # reseeding per trial makes the trial sequence repeatable
        study.sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED + n)
        trial = study.ask()
        params = {"max_lr": trial.suggest_float("max_lr", *LEARNING_RATE_RANGE, log=True),
                  "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
                  "dropout": trial.suggest_float("dropout", *DROPOUT_RANGE)}
        print(f"trial {n}  {params}", flush=True)
        result = fit(x_train, y_train, x_val, y_val, target_columns, epochs=epochs, **params)
        study.tell(trial, result["best_metric"])
        # highest value wins, ties to the earlier trial
        if best is None or result["best_metric"] > best["best_metric"]:
            best = {**result, **params, "trial": n}
    return {"model": best["state"], "mean": mean, "sd": sd, "dropout": best["dropout"],
            "max_lr": best["max_lr"], "weight_decay": best["weight_decay"], "trial": best["trial"],
            "best_epoch": best["best_epoch"], "selection_pr_auc": best["best_metric"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", default="results/model.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = search(signals.load_cache(args.cache_dir), device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(selected, args.out)
    print(f"trial {selected['trial']}, epoch {selected['best_epoch']}, "
          f"fold 8 PR-AUC {selected['selection_pr_auc']:.4f}, saved {args.out}")


if __name__ == "__main__":
    main()
