import argparse
import json
from pathlib import Path

import torch

from src import comparators, conformal, evaluate, model, signals

CALIBRATION_FOLD = 9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = signals.load_cache(args.cache_dir)
    net, mean, sd = model.load_model(results / "model.pt", device)
    rows = signals.fold_rows(cache, [CALIBRATION_FOLD])
    scores = model.predict(net, model.standardise(cache["signals"], rows, mean, sd, device))
    signals.save_scores(results / "fold9_scores.npz", cache, rows, scores)

    columns, names = signals.target_columns(cache)
    s, y = scores[:, columns], cache["labels"][rows][:, columns]
    # the layer uses raw scores; only the probability rule uses the Platt map
    layer = conformal.fit(s, y, names)
    marginal = comparators.marginal_fit(s, y, names)
    rule = comparators.probability_fit(s, y, names, comparators.layer_flagged_counts(layer, s))
    conformal.save_thresholds(layer, results / "layer.npz")
    conformal.save_thresholds(marginal, results / "marginal.npz")
    comparators.save_rule(rule, results / "probability_rule.npz")
    report = evaluate.calibration_report(layer, marginal, rule, s, y)
    (results / "calibration_report.json").write_text(json.dumps(report, indent=1))

    print("statement  positives   q_pos    q_neg   marginal q  band width")
    for j, name in enumerate(names):
        print(f"{name:9s} {layer.n_pos[j]:9d}  {layer.q_pos[j]:.4f}  {layer.q_neg[j]:.4f}  "
              f"{marginal.q_pos[j]:.4f}      {rule.w[j]:.5f}")


if __name__ == "__main__":
    main()
