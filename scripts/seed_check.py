import argparse
import json
from pathlib import Path

import numpy as np

from src import arms, model, signals, train

SPLIT = 1
SEEDS = (0, 1, 2, 3, 4, 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--allow-cpu", action="store_true", help="start on the CPU, to check the code runs")
    args = parser.parse_args()
    folder = Path(args.results) / "arms"
    device = model.gpu_device(args.allow_cpu)
    cache = signals.load_cache(args.cache_dir)
    ranking = json.loads((Path(args.results) / "arm_comparison.json").read_text())["ranking"]["ranking"]
    trials = json.loads((folder / "trials.json").read_text())["arm_searches"]
    out = {"split": SPLIT, "pair": ranking[:2], "fits": {}}
    target_columns, _ = signals.target_columns(cache)
    for arm in ranking[:2]:
        with np.load(folder / f"{arm}_S{SPLIT}.npz") as z:
            selected = int(z["trial"])
        trial = next(t for t in trials if t["arm"] == arm and t["split"] == SPLIT and t["trial"] == selected)
        out["fits"][arm] = []
        # only the training seed changes; seed 0 repeats the original fit
        for seed in SEEDS:
            oof, best, _ = arms.run_study(cache, arm, SPLIT, device, Path(args.run_dir) / f"{arm}_seed{seed}",
                                          seed=seed, trial=trial)
            outer = oof["role"] == "outer"
            value = train.macro_pr_auc(oof["labels"][outer], oof["scores"][outer], target_columns)
            out["fits"][arm].append({"seed": seed, "outer_pr_auc": value, "inner_pr_auc": best["best_metric"],
                                     "best_epoch": best["best_epoch"]})
            print(f"{arm:14s} seed {seed}  outer PR-AUC {value:.4f}", flush=True)
    (folder / "seeds.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
