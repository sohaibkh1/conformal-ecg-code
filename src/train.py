# training follows the PTB-XL benchmark's code (github.com/helme/ecg_ptbxl_benchmarking, commit cdbf4e66) and
# fastai 1.0.61, which it pins: the standardisation, the random crops, the batches, AdamW and the one cycle schedule
import os
# deterministic GPU arithmetic needs this before CUDA starts
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import math
import random
import tempfile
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
# the PTB-XL benchmark's own settings, used for the baseline fit
BENCHMARK = {"max_lr": 1e-2, "weight_decay": 1e-2, "dropout": 0.5}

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


def capture_rng(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "generator": generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["generator"])


def save_atomic(obj, path):
    # a job killed while writing leaves the previous file intact
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(x_train, y_train, x_val, y_val, target_columns, max_lr, weight_decay, dropout,
        epochs=EPOCHS, seed=TRAIN_SEED, arch="resnet1d_wang", loss_fn=None, batches=None, run_dir=None):
    """Train and keep the epoch with the best validation PR-AUC; with run_dir a stopped fit continues."""
    device = x_train.device
    loss_fn = loss_fn or F.binary_cross_entropy_with_logits
    batches = batches or train_batches
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = model.build_model(dropout, arch=arch).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=max_lr / START_DIVISOR, betas=BETAS,
                                  weight_decay=weight_decay)
    n_train = x_train.shape[0]
    steps_per_epoch = n_train // BATCH
    total_steps = steps_per_epoch * epochs
    state = {"epoch": 0, "best_metric": -1.0, "best_epoch": -1, "best_state": None, "best_scores": None,
             "history": []}
    checkpoint = Path(run_dir) / "last.pt" if run_dir else None
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint is not None and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        net.load_state_dict(saved.pop("model"))
        optimizer.load_state_dict(saved.pop("optimizer"))
        restore_rng(saved.pop("rng"), generator)
        state = saved
        print(f"  continuing after epoch {state['epoch']}", flush=True)

    step = state["epoch"] * steps_per_epoch
    for epoch in range(state["epoch"], epochs):
        net.train()
        loss_sum = 0.0
        for rows in batches(n_train, generator):
            lr, beta1 = one_cycle(step, total_steps, max_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
                group["betas"] = (beta1, group["betas"][1])
            loss = loss_fn(net(random_crops(x_train, rows, generator)), y_train[rows.to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            step += 1
        scores = model.predict(net, x_val)
        metric = macro_pr_auc(y_val, scores, target_columns)
        state["history"].append({"epoch": epoch + 1, "train_loss": loss_sum / steps_per_epoch, "pr_auc": metric})
        # ties keep the earlier epoch
        if metric > state["best_metric"]:
            state.update(best_metric=metric, best_epoch=epoch + 1, best_scores=scores,
                         best_state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        state["epoch"] = epoch + 1
        if checkpoint is not None:
            save_atomic({**state, "model": net.state_dict(), "optimizer": optimizer.state_dict(),
                         "rng": capture_rng(generator)}, checkpoint)
        print(f"  epoch {epoch + 1:2d}/{epochs}  loss {loss_sum / steps_per_epoch:.4f}  PR-AUC {metric:.4f}",
              flush=True)
    final_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return {"state": state["best_state"], "best_epoch": state["best_epoch"], "best_metric": state["best_metric"],
            "best_scores": state["best_scores"], "history": state["history"], "final_state": final_state}


def suggest_shared(trial):
    return {"max_lr": trial.suggest_float("max_lr", *LEARNING_RATE_RANGE, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
            # the search records dropout under the name ps, and its sampler depends on that name
            "dropout": trial.suggest_float("ps", *DROPOUT_RANGE)}


def search(x_train, y_train, x_val, y_val, target_columns, sampler_seed, n_trials=N_TRIALS, epochs=EPOCHS,
           run_dir=None, suggest=suggest_shared, fit_options=None):
    """Optuna TPE, one trial after another; the highest validation PR-AUC wins, ties to the earlier trial."""
    # with run_dir each finished trial is saved, and a search run again repeats the same suggestions and
    # continues where it stopped. fit_options turns a trial's settings into the fit's loss and batches.
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fit_options = fit_options or (lambda params: {})
    # the study lives in an SQLite file: Optuna reads its history back through the database, and that
    # rounding is part of what it suggests next
    database = tempfile.TemporaryDirectory()
    storage = optuna.storages.RDBStorage(f"sqlite:///{Path(database.name, 'study.db').as_posix()}")
    study = optuna.create_study(direction="maximize", storage=storage)
    trials = []
    for n in range(n_trials):
        # reseeding per trial makes the trial sequence repeatable
        study.sampler = optuna.samplers.TPESampler(seed=sampler_seed(n))
        trial = study.ask()
        params = suggest(trial)
        trial_dir = Path(run_dir) / f"trial{n:02d}" if run_dir else None
        done = trial_dir / "result.pt" if trial_dir else None
        if done is not None and done.exists():
            result = torch.load(done, map_location="cpu", weights_only=False)
            if result["params"] != params:
                raise RuntimeError(f"trial {n} was run with {result['params']}, the search now suggests {params}")
        else:
            print(f"trial {n}  {params}", flush=True)
            if trial_dir is not None:
                trial_dir.mkdir(parents=True, exist_ok=True)
            shared = {k: params[k] for k in ("max_lr", "weight_decay", "dropout")}
            result = fit(x_train, y_train, x_val, y_val, target_columns, epochs=epochs, run_dir=trial_dir,
                         **shared, **fit_options(params))
            result.pop("final_state")
            result.update(params=params, trial=n)
            if trial_dir is not None:
                save_atomic(result, done)
                (trial_dir / "last.pt").unlink(missing_ok=True)
        study.tell(trial, result["best_metric"])
        trials.append(result)
    storage.engine.dispose()
    database.cleanup()
    best = max(trials, key=lambda r: (r["best_metric"], -r["trial"]))
    return best, trials


def development_data(cache, train_rows, val_rows, device):
    mean, sd = fit_standardiser(cache["signals"], train_rows)
    x_train = model.standardise(cache["signals"], train_rows, mean, sd, device)
    y_train = torch.from_numpy(cache["labels"][train_rows].astype(np.float32)).to(device)
    x_val = model.standardise(cache["signals"], val_rows, mean, sd, device)
    return x_train, y_train, x_val, cache["labels"][val_rows], mean, sd


def final_search(cache, device, run_dir=None, n_trials=N_TRIALS, epochs=EPOCHS):
    """The unweighted arm searched on folds 1 to 7 and fold 8, giving the model used for calibration."""
    set_determinism()
    target_columns, _ = signals.target_columns(cache)
    x_train, y_train, x_val, y_val, mean, sd = development_data(
        cache, signals.fold_rows(cache, TRAIN_FOLDS), signals.fold_rows(cache, [SELECTION_FOLD]), device)
    best, trials = search(x_train, y_train, x_val, y_val, target_columns, lambda n: SAMPLER_SEED + n,
                          n_trials, epochs, run_dir)
    p = best["params"]
    return {"model": best["state"], "mean": mean, "sd": sd, "dropout": p["dropout"], "max_lr": p["max_lr"],
            "weight_decay": p["weight_decay"], "trial": best["trial"], "best_epoch": best["best_epoch"],
            "selection_pr_auc": best["best_metric"]}, trials


def baseline(cache, device, arch="resnet1d_wang", run_dir=None, epochs=EPOCHS, seed=TRAIN_SEED):
    """One fit with the benchmark's settings on folds 1 to 7; fold 8 scores from the final and best epochs."""
    set_determinism()
    target_columns, _ = signals.target_columns(cache)
    val_rows = signals.fold_rows(cache, [SELECTION_FOLD])
    x_train, y_train, x_val, y_val, mean, sd = development_data(
        cache, signals.fold_rows(cache, TRAIN_FOLDS), val_rows, device)
    result = fit(x_train, y_train, x_val, y_val, target_columns, epochs=epochs, seed=seed, arch=arch,
                 run_dir=run_dir, **BENCHMARK)
    net = model.build_model(BENCHMARK["dropout"], arch=arch).to(device)
    net.load_state_dict(result["final_state"])
    final_scores = model.predict(net, x_val)
    return {"final_scores": final_scores, "best_scores": result["best_scores"], "final_epoch": epochs,
            "best_epoch": result["best_epoch"], "history": result["history"], "rows": val_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--baseline", action="store_true", help="one fit with the benchmark's settings")
    parser.add_argument("--arch", default="resnet1d_wang", choices=sorted(model.ARCHITECTURES))
    parser.add_argument("--out", default="results/model.pt")
    parser.add_argument("--run-dir", help="folder for checkpoints, so a stopped job can continue")
    parser.add_argument("--allow-cpu", action="store_true", help="start on the CPU, to check the code runs")
    args = parser.parse_args()
    device = model.gpu_device(args.allow_cpu)
    cache = signals.load_cache(args.cache_dir)
    if args.baseline:
        res = baseline(cache, device, args.arch, args.run_dir)
        for name in ("final", "best"):
            signals.save_scores(Path(args.out).with_name(f"baseline_{args.arch}_{name}.npz"), cache, res["rows"],
                                res[f"{name}_scores"], targets=np.array(signals.target_columns(cache)[1]),
                                epoch=res[f"{name}_epoch"])
        print(f"best epoch {res['best_epoch']}, saved fold 8 scores next to {args.out}")
        return
    selected, _ = final_search(cache, device, args.run_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(selected, args.out)
    print(f"trial {selected['trial']}, epoch {selected['best_epoch']}, "
          f"fold 8 PR-AUC {selected['selection_pr_auc']:.4f}, saved {args.out}")


if __name__ == "__main__":
    main()
