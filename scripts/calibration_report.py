import argparse
import json
from pathlib import Path

from src import comparators, conformal, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    rule = comparators.load_rule(results / "probability_rule.npz")
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", list(layer.statements))
    report = evaluate.calibration_report(layer, marginal, rule, s9, y9)
    (results / "calibration_report.json").write_text(json.dumps(report, indent=1))
    print("statement   n  rank     lowest    second   at/above  abstain")
    for row, rate in zip(report["lowest_positives"], report["layer_abstention_rate"]):
        print(f"{row['statement']:9s} {row['n_pos']:3d} {row['rank']:4d}  {row['lowest']:.3e} {row['second_lowest']:.3e}  "
              f"{row['share_at_or_above']:.4f}   {rate:.4f}")
    print(f"flagged for at least one statement {report['share_flagged_for_at_least_one']:.4f}")
    print(f"band overshoot {sum(report['band_overshoot'])}, MCC ties {sum(m > 1 for m in report['mcc_maximisers'])}, "
          f"clipped scores {sum(sum(v) for v in report['clip_counts'].values())}")
    print("no finite threshold at alpha 0.05:", report["grid"]["layer_uncalibrated_pos"]["0.05"])


if __name__ == "__main__":
    main()
