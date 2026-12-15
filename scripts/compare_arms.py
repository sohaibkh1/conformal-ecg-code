import argparse
import json
from pathlib import Path

from src import arms, compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    folder = Path(args.results) / "arms"

    ranking = compare.rank(folder)
    first, second = ranking["ranking"][:2]
    bootstrap = compare.paired_bootstrap(folder, first, second)
    # the bootstrap interval includes zero, so macro MCC decides between the top two
    mcc = compare.macro_mcc(folder, [first, second])
    layer = compare.layer_on_arms(folder)
    coverage = compare.coverage_check(layer)
    pooling = compare.pooling(folder)

    trials = json.loads((folder / "trials.json").read_text())["arm_searches"]
    overlap = {f"S{s}": compare.search_overlap({a: [t for t in trials if t["arm"] == a and t["split"] == s]
                                                 for a in arms.ARMS}) for s in arms.SPLITS}
    off_settings = compare.off_setting_pairs(trials)
    # step 6 reads this file's ranking, so the first run comes before seeds.json and has no seed spread
    spread = None
    if (folder / "seeds.json").exists():
        seeds = json.loads((folder / "seeds.json").read_text())
        pair = seeds["pair"]
        spread = compare.seed_spread(
            {a: [f["outer_pr_auc"] for f in seeds["fits"][a] if f["seed"] > 0] for a in pair},
            ranking["pooled"][pair[0]]["macro_pr_auc"] - ranking["pooled"][pair[1]]["macro_pr_auc"],
            ranking["per_split_outer"][pair[0]]["S1"] - ranking["per_split_outer"][pair[1]]["S1"])

    out = {"ranking": ranking, "bootstrap": bootstrap, "mcc": mcc, "layer_on_arms": layer,
           "coverage_check": coverage, "pooling": pooling, "search_overlap": overlap,
           "off_setting_pairs": off_settings, "seed_spread": spread}
    (Path(args.results) / "arm_comparison.json").write_text(json.dumps(out, indent=1, default=float))

    for a in ranking["ranking"]:
        print(f"{a:14s} pooled macro PR-AUC {ranking['pooled'][a]['macro_pr_auc']:.4f}")
    print(f"{first} minus {second}: {bootstrap['observed_gap']:+.4f}, interval "
          f"[{bootstrap['interval'][0]:.4f}, {bootstrap['interval'][1]:.4f}]")
    print("macro MCC " + ", ".join(f"{a} {v:.5f}" for a, v in mcc["macro_mcc"].items()) + f"; chosen: {mcc['winner']}")
    for a in arms.ARMS:
        m = layer["pooled"][a]["macro"]
        print(f"layer on {a:14s} coverage {m['coverage']:.4f}  abstention {m['abstention']:.4f}")
    print(f"coverage check mean u {coverage['mean_u']:.4f}, in band {coverage['in_band']}")
    print(f"pooling: {pooling['with_clamped']['reading']}; {pooling['without_clamped']['reading']} "
          f"without clamped statements")
    if spread:
        print(f"seed range {spread['larger_range']:.4f}: {spread['reading']}")


if __name__ == "__main__":
    main()
