import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src import model, signals, train

# fits needed by the arm comparison (4 arms x 4 splits x 20 trials) and by half of it
FITS = {"full comparison": 320, "half": 160}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def set_mode(deterministic):
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def time_fit(arch, deterministic, x_train, y_train, x_val, device, epochs, time_validation):
    set_mode(deterministic)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    net = model.build_model(0.5, arch=arch).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=train.BENCHMARK["max_lr"] / train.START_DIVISOR,
                                  betas=train.BETAS, weight_decay=train.BENCHMARK["weight_decay"])
    total_steps = (len(x_train) // train.BATCH) * train.EPOCHS
    step, epoch_times, val_times = 0, [], []
    for _ in range(epochs):
        net.train()
        sync(device)
        start = time.time()
        for rows in train.train_batches(len(x_train), generator):
            lr, beta1 = train.one_cycle(step, total_steps, train.BENCHMARK["max_lr"])
            for group in optimizer.param_groups:
                group["lr"], group["betas"] = lr, (beta1, group["betas"][1])
            loss = F.binary_cross_entropy_with_logits(net(train.random_crops(x_train, rows, generator)),
                                                      y_train[rows.to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
        sync(device)
        epoch_times.append(time.time() - start)
        if time_validation:
            start = time.time()
            model.predict(net, x_val)
            sync(device)
            val_times.append(time.time() - start)
    start = time.time()
    model.predict(net, x_val)
    sync(device)
    return {"params": model.count_params(net), "epoch_s": epoch_times, "val_s": val_times,
            "predict_s": time.time() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--arch", default="both", choices=["both", *model.ARCHITECTURES])
    parser.add_argument("--determinism", default="off", choices=["off", "on", "both"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out", default="timing.json")
    parser.add_argument("--allow-cpu", action="store_true", help="start on the CPU, to check the code runs")
    args = parser.parse_args()
    device = model.gpu_device(args.allow_cpu)
    cache = signals.load_cache(args.cache_dir)
    train_rows = signals.fold_rows(cache, train.TRAIN_FOLDS)
    val_rows = signals.fold_rows(cache, [train.SELECTION_FOLD])
    x_train, y_train, x_val, _, _, _ = train.development_data(cache, train_rows, val_rows, device)

    archs = list(model.ARCHITECTURES) if args.arch == "both" else [args.arch]
    # both modes alternate twice, so drift in the card's clock hits each equally
    modes = {"off": [False], "on": [True], "both": [False, True, False, True]}[args.determinism]
    results = {}
    for arch in archs:
        for i, deterministic in enumerate(modes):
            key = f"{arch} determinism {'on' if deterministic else 'off'} run {i + 1}"
            r = time_fit(arch, deterministic, x_train, y_train, x_val, device, args.epochs, args.determinism == "both")
            results[key] = r
            steady = r["epoch_s"][-1]
            fit = train.EPOCHS * steady + r["predict_s"]
            print(f"{key}: {r['params']:,} parameters, last epoch {steady:.2f} s, 50 epoch fit about {fit / 60:.1f} min, "
                  + ", ".join(f"{name} {n * fit / 3600:.1f} GPU h" for name, n in FITS.items()))
    if args.determinism == "both":
        for arch in archs:
            # steady epochs only: the first epoch carries start up costs
            per_mode = {}
            for mode in ("off", "on"):
                runs = [r for k, r in results.items() if k.startswith(f"{arch} determinism {mode}")]
                epoch = np.mean([e for r in runs for e in r["epoch_s"][1:]])
                val = np.mean([v for r in runs for v in r["val_s"][1:]])
                per_mode[mode] = train.EPOCHS * (epoch + val)
            print(f"{arch}: determinism costs {100 * (per_mode['on'] / per_mode['off'] - 1):+.1f}% per fit")
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
