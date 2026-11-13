import argparse
from pathlib import Path

import torch

from src import model, signals

TEST_FOLD = 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # run once, after calibration
    cache = signals.load_cache(args.cache_dir)
    net, mean, sd = model.load_model(results / "model.pt", device)
    rows = signals.fold_rows(cache, [TEST_FOLD])
    scores = model.predict(net, model.standardise(cache["signals"], rows, mean, sd, device))
    signals.save_scores(results / "fold10_scores.npz", cache, rows, scores)
    print(f"scored {len(rows)} fold 10 records")


if __name__ == "__main__":
    main()
