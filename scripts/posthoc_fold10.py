import argparse
import json
from pathlib import Path

import numpy as np

from src import comparators, conformal, evaluate, posthoc

# shares answered automatically at which Figure 10's curves are compared, beside the frozen points
CURVE_SHARES = (0.80, 0.87, 0.93)
BAND_SHARES = (0.28, 0.29, 0.30)


def difference(v):
    return f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"


def row_text(name, r):
    return (f"{name:16s} {r['abstention']:.4f} {r['coverage']:.4f} {r['selective_risk']:.4f} "
            f"{r['automated_yes']:4d} ({r['false_yes']} false, {r['automated_yes_right']} right) {r['positives_no']:3d} "
            f"lowest {r['lowest']['coverage']:.3f} ({r['lowest']['statement']}) under 0.80 {r['under_line']} "
            f"below benchmark {r['below_benchmark']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    rule = comparators.load_rule(results / "probability_rule.npz")
    names = list(layer.statements)
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, _ = evaluate.load_scores(results / "fold10_scores.npz", names)
    fold10 = json.loads((results / "fold10_results.json").read_text())
    floor = posthoc.benchmarks(y9)
    frozen = {"layer": conformal.apply(layer, s10), "marginal": conformal.apply(marginal, s10),
              "probability": comparators.probability_apply(rule, s10)}
    draws = posthoc.resample_rows(frozen, y10, patient10)
    flagged9 = conformal.flagged(conformal.apply(layer, s9))
    n_flagged = flagged9.sum(axis=0)
    out = {"seed": evaluate.BOOTSTRAP_SEED, "resamples": len(draws)}

    # rules that send about as many answers to review as the layer, and H1's marginal rule
    def marginal_at(alpha):
        return conformal.apply(comparators.marginal_fit(s9, y9, names, alpha=alpha), s10)

    rules = {"layer": frozen["layer"], "probability": frozen["probability"],
             "marginal_0.30": marginal_at(0.30), "marginal_0.29": marginal_at(0.29),
             "top_scores": posthoc.top_scores_flagged(s9, s10, n_flagged), "marginal_0.10": frozen["marginal"]}
    rules.update({f"band_{share:.2f}": posthoc.band_at_share(rule, s9, s10, share) for share in BAND_SHARES})
    out["workload"] = {name: posthoc.rule_row(codes, y10, names, floor) for name, codes in rules.items()}
    out["layer_less"] = {name: posthoc.paired(frozen["layer"], rules[name], y10, draws)
                         for name in ("marginal_0.30", "top_scores", "band_0.30", "probability")}
    # H3's comparator flags each statement at the layer's fold 9 rate
    rate = flagged9.mean(axis=0)
    out["comparator_rate"] = {"per_statement": rate.tolist(),
                              "lowest": {"statement": names[int(rate.argmin())], "rate": float(rate.min())},
                              "highest": {"statement": names[int(rate.argmax())], "rate": float(rate.max())}}

    # the probability rule's band measured four ways
    shapes = posthoc.band_shapes(rule, s9, s10, n_flagged)
    out["band_shapes"] = {"frozen_rebuilt": bool(np.array_equal(shapes["probability"], frozen["probability"]))}
    for name, codes in shapes.items():
        row = posthoc.rule_row(codes, y10, names, floor)
        d = posthoc.paired(frozen["layer"], codes, y10, draws)
        row["layer_gain"], row["layer_added_risk"] = d["coverage"], d["selective_risk"]
        # a bound exactly at zero does not pass, as in H3
        row["gain_leg"] = bool(d["coverage"][1] > 0)
        row["risk_leg"] = bool(d["selective_risk"][2] < evaluate.H3_RISK_MARGIN)
        out["band_shapes"][name] = row

    # counts pooled over the 18 statements instead of the macro
    observed = {name: posthoc.pooled(frozen[name], y10) for name in evaluate.RULES}
    resampled = {name: np.array([posthoc.pooled(frozen[name][r], y10[r]) for r in draws]) for name in evaluate.RULES}
    out["pooled"] = {}
    for name in evaluate.RULES:
        low, high = np.percentile(resampled[name], [2.5, 97.5], axis=0)
        out["pooled"][name] = {"coverage": [float(observed[name][0]), float(low[0]), float(high[0])],
                               "selective_risk": [float(observed[name][1]), float(low[1]), float(high[1])]}
    gap = resampled["layer"] - resampled["probability"]
    low, high = np.percentile(gap, [2.5, 97.5], axis=0)
    seen = observed["layer"] - observed["probability"]
    out["pooled"]["h3"] = {"gain": [float(seen[0]), float(low[0]), float(high[0])],
                           "added_risk": [float(seen[1]), float(low[1]), float(high[1])],
                           "gain_leg": bool(low[0] > 0), "risk_leg": bool(high[1] < evaluate.H3_RISK_MARGIN)}

    # Figure 10's curves read at equal workload; the layer's curve leaves out its uncalibrated point
    curves = fold10["curves"]
    layer_curve = posthoc.curve([p for p in curves["layer"] if not p["uncalibrated_pos"]])
    frozen_share = 1 - fold10["macro"]["layer.abstention.macro"][0]
    h1_share = 1 - fold10["macro"]["marginal.abstention.macro"][0]
    # read at the layer's own grid points too
    shares = set(CURVE_SHARES) | {h1_share} | set(layer_curve[0].tolist())
    out["curves"] = {"layer_frozen_share": frozen_share, "marginal_h1_share": h1_share,
                     "layer_grid_shares": layer_curve[0].tolist(),
                     "marginal_less_layer": posthoc.curve_gap(posthoc.curve(curves["marginal"]), layer_curve, shares),
                     "band_less_layer": posthoc.curve_gap(posthoc.curve(curves["band"]), layer_curve, shares)}

    (results / "posthoc_fold10.json").write_text(json.dumps(out, indent=1))

    print(f"{out['resamples']} patient resamples, seed {out['seed']}")
    print("rules at the layer's workload: abstention, coverage, selective risk, automated yes, positives no")
    for name, r in out["workload"].items():
        print(row_text(name, r))
    for name, d in out["layer_less"].items():
        print(f"layer less {name:13s} coverage {difference(d['coverage'])}, selective risk "
              f"{difference(d['selective_risk'])}, abstention {difference(d['abstention'])}")
    h3 = fold10["H3"]
    same = out["layer_less"]["probability"]["coverage"] == h3["gain"] and out["layer_less"]["probability"]["selective_risk"] == h3["added_risk"]
    print(f"layer less the probability rule equals H3's gain and added risk in fold10_results.json: {same}")
    c = out["comparator_rate"]
    print(f"comparator's flagged share on fold 9: {c['lowest']['rate']:.3f} ({c['lowest']['statement']}) to "
          f"{c['highest']['rate']:.3f} ({c['highest']['statement']})")
    print(f"band shapes (the frozen one rebuilt from fold 9 gives the saved sets: {out['band_shapes']['frozen_rebuilt']})")
    for name, r in out["band_shapes"].items():
        if name != "frozen_rebuilt":
            print(f"{row_text(name, r)}\n    gain {difference(r['layer_gain'])}, added risk "
                  f"{difference(r['layer_added_risk'])}, gain leg {r['gain_leg']}, risk leg {r['risk_leg']}")
    for name in evaluate.RULES:
        p = out["pooled"][name]
        print(f"pooled {name:11s} coverage {p['coverage'][0]:.4f} [{p['coverage'][1]:.4f}, {p['coverage'][2]:.4f}], "
              f"selective risk {p['selective_risk'][0]:.4f} [{p['selective_risk'][1]:.4f}, {p['selective_risk'][2]:.4f}]")
    p = out["pooled"]["h3"]
    print(f"pooled H3: gain {difference(p['gain'])}, added risk {difference(p['added_risk'])}, "
          f"gain leg {p['gain_leg']}, risk leg {p['risk_leg']}")
    for name in ("marginal_less_layer", "band_less_layer"):
        g = out["curves"][name]
        print(f"{name}: " + "; ".join(f"{d:+.4f} at {x:.4f}" for x, d in g["at"])
              + "; sign changes at " + ", ".join(f"{x:.4f}" for x in g["sign_changes"]))


if __name__ == "__main__":
    main()
