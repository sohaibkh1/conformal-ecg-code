import argparse
import json
from pathlib import Path

import numpy as np

from src import comparators, conformal, evaluate, other_methods as om, posthoc
from src.data import fifth_percentile

FIELDS = ("records_flagged", "abstention", "coverage", "coverage_yes", "below_benchmark", "below_floor_yes",
          "wrong_automatic", "false_yes", "positives_no", "automated_yes", "automated_yes_right", "selective_risk",
          "positives_empty")
LEAVE_OUT = ("LPFB", "ISCAS")


def full_row(sets, y, names, floor):
    """The Results tables' figures for one rule, with coverage by yes and the records sent to review."""
    r = posthoc.rule_row(sets, y, names, floor)
    stats, _ = evaluate.rule_stats(sets, y)
    r["coverage_yes"] = float(stats["coverage_yes"].mean())
    r["below_floor_yes"] = int((stats["coverage_yes"] < floor).sum())
    r["records_flagged"] = float(conformal.flagged(sets).any(axis=1).mean())
    r["wrong_automatic"] = r["false_yes"] + r["positives_no"]
    r["positives_empty"] = int(((sets == conformal.EMPTY) & y).sum())
    r["coverage_yes_per_statement"] = stats["coverage_yes"].tolist()
    return r


def summary(rows):
    out = {}
    for f in FIELDS:
        v = np.array([r[f] for r in rows], dtype=float)
        p5, p95 = np.percentile(v, [5, 95])
        out[f] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "p5": float(p5),
                  "p95": float(p95)}
    return out


def spread(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    layer = conformal.load_thresholds(results / "layer.npz")
    marginal = conformal.load_thresholds(results / "marginal.npz")
    names = list(layer.statements)
    m = len(names)
    s9, y9, _, _ = evaluate.load_scores(results / "fold9_scores.npz", names)
    s10, y10, patient10, _ = evaluate.load_scores(results / "fold10_scores.npz", names)
    n9 = y9.sum(0)
    floor = posthoc.benchmarks(y9)

    def row(sets):
        return full_row(sets, y10, names, floor)

    layer_sets = conformal.apply(layer, s10)
    layer40 = conformal.fit(s9, y9, names, alpha_pos=om.MATCH_LEVEL[0], alpha_neg=om.MATCH_LEVEL[1])
    layer40_sets = conformal.apply(layer40, s10)
    out = {"rows": {"layer": row(layer_sets), "marginal": row(conformal.apply(marginal, s10)),
                    "layer_0.40": row(layer40_sets)}}

    # clustered calibration: the paper's own tuning rule, then its sensitivity grid
    def run(gamma, n_clusters):
        rows, nulls, used, infinite = [], [], [], []
        null_by_statement = np.zeros(m)
        for i in range(om.N_SPLITS):
            thresholds, cluster, k = om.clustered(layer, s9, y9, gamma, n_clusters, om.SPLIT_SEED + i)
            rows.append(row(conformal.apply(thresholds, s10)))
            nulls.append(int((cluster == -1).sum()))
            null_by_statement += cluster == -1
            used.append(k)
            infinite.append(int((~np.isfinite(thresholds.q_pos)).sum()))
        return rows, nulls, used, infinite, null_by_statement / om.N_SPLITS

    tuning = om.tuning_rule(n9)
    rule_rows, nulls, used, infinite, null_share = run(tuning["gamma"], max(tuning["clusters"], 1))
    per_statement = []
    for j, name in enumerate(names):
        cov = np.array([r["coverage_per_statement"][j] for r in rule_rows])
        per_statement.append({
            "statement": name, "positives_fold9": int(n9[j]), "null_share": float(null_share[j]),
            "coverage": float(cov.mean()),
            "coverage_yes": float(np.mean([r["coverage_yes_per_statement"][j] for r in rule_rows])),
            "below_floor_share": float((cov < floor[j]).mean()),
            "abstention": float(np.mean([r["abstention_per_statement"][j] for r in rule_rows]))})
    grid = []
    all_rows = []
    for gamma in om.GAMMAS:
        for n_clusters in om.CLUSTERS:
            rows, g_nulls = run(gamma, n_clusters)[:2]
            all_rows += rows
            grid.append({"gamma": gamma, "clusters": n_clusters, "null_mean": float(np.mean(g_nulls)),
                         **{f: float(np.mean([r[f] for r in rows])) for f in FIELDS}})
    out["clustered"] = {
        "tuning_rule": tuning, "seed": om.SPLIT_SEED, "splits": om.N_SPLITS,
        "their_rule": {"summary": summary(rule_rows), "null": spread(nulls), "clusters_used": spread(used),
                       "no_finite_threshold": spread(infinite), "per_statement": per_statement},
        "grid": grid,
        "grid_range": {f: {"min": min(g[f] for g in grid), "max": max(g[f] for g in grid)} for f in FIELDS},
        "all_splits_range": {f: {"min": float(min(r[f] for r in all_rows)), "max": float(max(r[f] for r in all_rows))}
                             for f in FIELDS}}

    # interpolated thresholds at the paper's weights, then one weight chosen on fold 9
    weights = {}
    for w in om.WEIGHTS:
        weights[f"{w:g}"] = row(conformal.apply(om.interpolate(layer, marginal, w), s10))
    keep = [j for j, n in enumerate(names) if n not in LEAVE_OUT]
    without = {f"{w:g}": float(conformal.flagged(conformal.apply(om.interpolate(layer, marginal, w), s10)[:, keep])
                               .any(axis=1).mean()) for w in (1.0, 0.999, 0.99)}
    lowest = [float(s9[y9[:, j], j].min()) for j in range(m)]
    target = om.share_flagged(layer40, s9)
    w_star = om.matched_weight(layer, marginal, s9, target)
    star_sets = conformal.apply(om.interpolate(layer, marginal, w_star), s10)
    star = row(star_sets)
    draws = posthoc.resample_rows({"interp": star_sets, "layer_0.40": layer40_sets}, y10, patient10)
    differences = {k: list(v) for k, v in posthoc.paired(star_sets, layer40_sets, y10, draws).items()}

    def diff_interval(f):
        v = np.array([f(star_sets[r], y10[r]) - f(layer40_sets[r], y10[r]) for r in draws])
        low, high = np.percentile(v, [2.5, 97.5])
        return [float(f(star_sets, y10) - f(layer40_sets, y10)), float(low), float(high)]

    def flagged_share(sets, y):
        return float(conformal.flagged(sets).any(axis=1).mean())

    def coverage_yes(sets, y):
        return float(((conformal.contains_yes(sets) & y).sum(0) / y.sum(0)).mean())

    def wrong(sets, y):
        return float((((sets == conformal.YES) & ~y) | ((sets == conformal.NO) & y)).sum())

    differences["records_flagged"] = diff_interval(flagged_share)
    differences["coverage_yes"] = diff_interval(coverage_yes)
    differences["wrong_automatic"] = diff_interval(wrong)
    macro_interval = {name: [float(x) for x in np.percentile([posthoc.macro(sets[r], y10[r])[0] for r in draws],
                                                             [2.5, 97.5])]
                      for name, sets in (("interp", star_sets), ("layer_0.40", layer40_sets))}
    own_floor = np.array([fifth_percentile(int(n), om.MATCH_LEVEL[0]) for n in n9])
    out["interpolated"] = {
        "weights": weights, "records_flagged_without": without, "lowest_calibration_positive": lowest,
        "positive_edge_0.999": (1 - om.interpolate(layer, marginal, 0.999).q_pos).tolist(),
        "matched": {"target_fold9": target, "step": float(om.WEIGHT_STEP), "weight": w_star, "row": star,
                    "less_layer_0.40": differences, "coverage_interval": macro_interval,
                    "seed": evaluate.BOOTSTRAP_SEED, "resamples": len(draws)},
        "layer_0.40_below_own_floor": int((np.array(out["rows"]["layer_0.40"]["coverage_per_statement"])
                                           < own_floor).sum())}

    # the exact binomial bound, 95% over the family of diagnoses by Bonferroni
    delta_each = om.DELTA / m
    bounds = []
    for j, name in enumerate(names):
        misses = int(((1.0 - s9[y9[:, j], j]) > layer.q_pos[j]).sum())
        n = int(n9[j])
        bounds.append({"statement": name, "positives_fold9": n, "misses_at_layer": misses,
                       "best_family": om.upper_bound(0, n, delta_each), "best_alone": om.upper_bound(0, n, om.DELTA),
                       "at_layer_family": om.upper_bound(misses, n, delta_each),
                       "at_layer_alone": om.upper_bound(misses, n, om.DELTA), "one_minus_floor": float(1 - floor[j])})
    out["binomial"] = {
        "family": m, "delta": om.DELTA, "target_miss": om.TARGET_MISS,
        "needed": {"family": om.positives_needed(delta_each), "family_of_9": om.positives_needed(om.DELTA / 9),
                   "alone": om.positives_needed(om.DELTA), "family_one_miss": om.positives_needed(delta_each, 1),
                   "alone_one_miss": om.positives_needed(om.DELTA, 1)},
        "per_statement": bounds,
        "reaching_target_family": int(sum(b["best_family"] <= om.TARGET_MISS for b in bounds))}

    (results / "other_methods.json").write_text(json.dumps(out, indent=1))
    r = out["clustered"]["their_rule"]["summary"]
    print(f"clustered, their rule: records sent to review {r['records_flagged']['mean']:.4f}, coverage "
          f"{r['coverage']['mean']:.4f}, below the floor {r['below_benchmark']['mean']:.2f}, wrong "
          f"{r['wrong_automatic']['mean']:.1f}")
    w = weights["0.999"]
    print(f"interpolated, weight 0.999: records sent to review {w['records_flagged']:.4f}, coverage {w['coverage']:.4f}, "
          f"below the floor {w['below_benchmark']}, wrong {w['wrong_automatic']}")
    print(f"interpolated, weight {w_star:.4f} chosen on fold 9: records {star['records_flagged']:.4f}, coverage "
          f"{star['coverage']:.4f}, below the floor {star['below_benchmark']}, wrong {star['wrong_automatic']}")
    print(f"binomial bound: {out['binomial']['needed']['family']} positives per diagnosis needed with no miss")


if __name__ == "__main__":
    main()
