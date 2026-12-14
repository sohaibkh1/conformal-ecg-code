import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import betabinom, rankdata
from sklearn.metrics import matthews_corrcoef

from . import arms, comparators, conformal, evaluate
from .train import macro_pr_auc

BOOTSTRAP_SEED = 20261028
POOLING_SEED = 20261029
N_BOOTSTRAP = 1000
CLAMP = 2.0 ** -24
COVERAGE_ALPHA = 0.10


def load_arm(oof_dir, arm):
    """One arm's four out of fold files, in split order."""
    out = []
    for split in arms.SPLITS:
        with np.load(Path(oof_dir) / f"{arm}_S{split}.npz") as z:
            out.append({k: z[k] for k in z.files})
    return out


def target_columns(files):
    order = [str(x) for x in files[0]["statements"]]
    names = [str(t) for t in files[0]["targets"]]
    return [order.index(t) for t in names], names


def pool_arm(files):
    """The outer rows of an arm's four files: each record of folds 1 to 8 once, sorted by ecg_id."""
    keep = [f["role"] == "outer" for f in files]
    ecg = np.concatenate([f["ecg_id"][k] for f, k in zip(files, keep)])
    order = np.argsort(ecg, kind="stable")
    pooled = {name: np.concatenate([f[name][k] for f, k in zip(files, keep)])[order]
              for name in ("ecg_id", "scores", "labels", "patient_id", "strat_fold")}
    return pooled


def rank(oof_dir):
    """Pooled out of fold macro PR-AUC over the 18 for each arm, with per split values beside it."""
    files = {a: load_arm(oof_dir, a) for a in arms.ARMS}
    cols, names = target_columns(files[arms.ARMS[0]])
    pooled, per_split = {}, {}
    for a in arms.ARMS:
        p = pool_arm(files[a])
        pooled[a] = {"macro_pr_auc": macro_pr_auc(p["labels"], p["scores"], cols), "n": int(len(p["ecg_id"]))}
        per_split[a] = {}
        for split, f in zip(arms.SPLITS, files[a]):
            outer = f["role"] == "outer"
            per_split[a][f"S{split}"] = macro_pr_auc(f["labels"][outer], f["scores"][outer], cols)
    ranking = sorted(arms.ARMS, key=lambda a: pooled[a]["macro_pr_auc"], reverse=True)
    return {"pooled": pooled, "per_split_outer": per_split, "ranking": ranking, "targets": names}


def paired_bootstrap(oof_dir, first, second, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Patient bootstrap of first minus second in pooled macro PR-AUC; both arms share every resample."""
    a, b = pool_arm(load_arm(oof_dir, first)), pool_arm(load_arm(oof_dir, second))
    cols, _ = target_columns(load_arm(oof_dir, first))
    order, starts, counts = evaluate.patient_rows(a["patient_id"])
    n_patients = len(counts)
    rng = np.random.default_rng(seed)
    gaps, values = [], {first: [], second: []}
    for _ in range(n_resamples):
        rows = evaluate.rows_of(rng.integers(0, n_patients, size=n_patients), order, starts, counts)
        if any(a["labels"][rows, c].sum() == 0 for c in cols):
            raise RuntimeError("a resample has a statement with no positive")
        va = macro_pr_auc(a["labels"][rows], a["scores"][rows], cols)
        vb = macro_pr_auc(b["labels"][rows], b["scores"][rows], cols)
        values[first].append(va)
        values[second].append(vb)
        gaps.append(va - vb)
    gaps = np.array(gaps)
    low, high = np.percentile(gaps, [2.5, 97.5])
    full = {first: macro_pr_auc(a["labels"], a["scores"], cols), second: macro_pr_auc(b["labels"], b["scores"], cols)}
    return {"arms": [first, second], "patients": n_patients, "records": int(len(a["patient_id"])), "seed": seed,
            "n_resamples": n_resamples, "full_pool": full, "observed_gap": full[first] - full[second],
            "mean_gap": float(gaps.mean()), "sd_gap": float(gaps.std(ddof=1)), "n_gaps_at_most_zero": int((gaps <= 0).sum()),
            "interval": [float(low), float(high)], "includes_zero": bool(low <= 0 <= high), "gaps": gaps.tolist(),
            "per_resample": {k: v for k, v in values.items()}}



def against_reference(oof_dir, reference="unweighted", n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Each arm minus the reference on the paired bootstrap's patient resamples: pooled macro PR-AUC, and the mean
    of the four splits' values. A resample in which a split has a statement with no positive gives no split mean."""
    pooled = {a: pool_arm(load_arm(oof_dir, a)) for a in arms.ARMS}
    cols, _ = target_columns(load_arm(oof_dir, reference))
    split = (pooled[reference]["strat_fold"] - 1) // 2
    order, starts, counts = evaluate.patient_rows(pooled[reference]["patient_id"])
    rng = np.random.default_rng(seed)

    def split_mean(p, rows):
        values = []
        for k in range(len(arms.SPLITS)):
            part = rows[split[rows] == k]
            if (p["labels"][part][:, cols].sum(0) == 0).any():
                return np.nan
            values.append(macro_pr_auc(p["labels"][part], p["scores"][part], cols))
        return float(np.mean(values))

    everyone = np.arange(len(split))
    observed = {a: {"pooled": macro_pr_auc(p["labels"], p["scores"], cols), "split_mean": split_mean(p, everyone)}
                for a, p in pooled.items()}
    draws = {a: {"pooled": [], "split_mean": []} for a in arms.ARMS}
    for _ in range(n_resamples):
        rows = evaluate.rows_of(rng.integers(0, len(counts), size=len(counts)), order, starts, counts)
        for a, p in pooled.items():
            draws[a]["pooled"].append(macro_pr_auc(p["labels"][rows], p["scores"][rows], cols))
            draws[a]["split_mean"].append(split_mean(p, rows))
    out = {"reference": reference, "seed": seed, "n_resamples": n_resamples, "observed": observed, "less_reference": {}}
    for a in arms.ARMS:
        if a == reference:
            continue
        out["less_reference"][a] = {}
        for key in ("pooled", "split_mean"):
            d = np.array(draws[a][key]) - np.array(draws[reference][key])
            d = d[np.isfinite(d)]
            low, high = np.percentile(d, [2.5, 97.5])
            out["less_reference"][a][key] = {"observed": observed[a][key] - observed[reference][key],
                                             "interval": [float(low), float(high)], "mean": float(d.mean()),
                                             "resamples": int(len(d))}
    return out

def macro_mcc(oof_dir, pair):
    """Thresholds set on each split's inner fold, applied to its outer pair; MCC per statement on the pool."""
    out = {"arms": list(pair), "thresholds": {}, "outer_mcc": {}, "macro_mcc": {}}
    for a in pair:
        files = load_arm(oof_dir, a)
        cols, names = target_columns(files)
        ecg, predicted, labels = [], [], []
        out["thresholds"][a] = {}
        for split, f in zip(arms.SPLITS, files):
            inner, outer = f["role"] == "inner", f["role"] == "outer"
            t = [comparators.mcc_threshold(f["scores"][inner, c], f["labels"][inner, c]) for c in cols]
            out["thresholds"][a][f"S{split}"] = t
            ecg.append(f["ecg_id"][outer])
            predicted.append(f["scores"][outer][:, cols].astype(np.float64) >= np.array(t))
            labels.append(f["labels"][outer][:, cols])
        order = np.argsort(np.concatenate(ecg), kind="stable")
        predicted, labels = np.concatenate(predicted)[order], np.concatenate(labels)[order]
        mcc = [float(matthews_corrcoef(labels[:, j], predicted[:, j].astype(np.int8))) for j in range(len(cols))]
        out["outer_mcc"][a], out["macro_mcc"][a] = mcc, float(np.mean(mcc))
        out["targets"], out["n_pooled"] = names, int(len(order))
    v = [out["macro_mcc"][a] for a in pair]
    out["winner"] = None if v[0] == v[1] else pair[int(np.argmax(v))]
    return out


def layer_counts(sets, labels):
    y = labels.astype(bool)
    flagged = conformal.flagged(sets)
    automated = ~flagged
    wrong = automated & (((sets == conformal.YES) & ~y) | ((sets == conformal.NO) & y))
    return {"pos": y.sum(0), "records": np.full(sets.shape[1], sets.shape[0]),
            "coverage": (y & (sets != conformal.NO)).sum(0), "coverage_yes": (y & conformal.contains_yes(sets)).sum(0),
            "flagged": flagged.sum(0), "automated": automated.sum(0), "wrong": wrong.sum(0)}


def layer_rates(k):
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"coverage": k["coverage"] / k["pos"], "coverage_yes": k["coverage_yes"] / k["pos"],
                "abstention": k["flagged"] / k["records"], "selective_risk": k["wrong"] / k["automated"]}


def layer_on_arms(oof_dir):
    """Each arm's out of fold scores through the conformal layer: calibrate on one outer fold, test on the other."""
    cells, pooled = [], {}
    for a in arms.ARMS:
        files = load_arm(oof_dir, a)
        cols, names = target_columns(files)
        arm_cells = []
        for split, f in zip(arms.SPLITS, files):
            outer = f["role"] == "outer"
            pair = arms.SPLITS[split]["outer"]
            for cal, test in (pair, pair[::-1]):
                mc, mt = outer & (f["strat_fold"] == cal), outer & (f["strat_fold"] == test)
                layer = conformal.fit(f["scores"][mc][:, cols], f["labels"][mc][:, cols], names)
                sets = conformal.apply(layer, f["scores"][mt][:, cols])
                k = layer_counts(sets, f["labels"][mt][:, cols])
                keep = layer.calibrated_pos & layer.calibrated_neg
                rt = layer_rates(k)
                cell = {"arm": a, "split": split, "cal": cal, "test": test, "n_test": int(mt.sum()),
                        "n_kept": int(keep.sum()), "keep": keep.tolist(), "any_flag": int(conformal.flagged(sets).any(1).sum()),
                        "counts": {x: v.tolist() for x, v in k.items()}, "rates": {q: v.tolist() for q, v in rt.items()},
                        "macro": {q: float(np.mean(v[keep])) for q, v in rt.items()}}
                cell["any_flag_share"] = cell["any_flag"] / cell["n_test"]
                arm_cells.append(cell)
        keep = np.logical_and.reduce([np.array(c["keep"]) for c in arm_cells])
        k = {x: sum(np.array(c["counts"][x]) for c in arm_cells) for x in arm_cells[0]["counts"]}
        rt = layer_rates(k)
        n = sum(c["n_test"] for c in arm_cells)
        pooled[a] = {"n_test": n, "n_kept": int(keep.sum()), "macro": {q: float(np.mean(v[keep])) for q, v in rt.items()},
                     "any_flag_share": sum(c["any_flag"] for c in arm_cells) / n,
                     "counts": {x: v.tolist() for x, v in k.items()}, "rates": {q: v.tolist() for q, v in rt.items()}}
        cells += arm_cells
    return {"targets": names, "cells": cells, "pooled": pooled}


def expected_coverage(n):
    rank_ = conformal.conformal_rank(int(n), COVERAGE_ALPHA)
    return rank_, rank_ / (n + 1)


def mid_p(x, m, n):
    """Mid p value of x of m test positives covered, under the beta binomial law of split conformal coverage."""
    rank_, _ = expected_coverage(n)
    d = betabinom(int(m), rank_, int(n) + 1 - rank_)
    below = d.cdf(x - 1) if x > 0 else 0.0
    return float(below + 0.5 * d.pmf(x)), float(0.5 * d.pmf(0)), float(1 - 0.5 * d.pmf(m))


def coverage_check(layer_result):
    """Observed coverage in each cell against rank / (n + 1), scored by mid p values; mean u is 0.5 under the law."""
    names, cells = layer_result["targets"], layer_result["cells"]
    index = {(c["arm"], c["split"], c["cal"], c["test"]): i for i, c in enumerate(cells)}
    rows, summary = [], []
    for c in cells:
        # the calibration positives of a cell are the test positives of its mirror cell
        n_cal = cells[index[(c["arm"], c["split"], c["test"], c["cal"])]]["counts"]["pos"]
        e_all, o_all = [], []
        for s, name in enumerate(names):
            m, x, n = c["counts"]["pos"][s], c["counts"]["coverage_yes"][s], n_cal[s]
            _, e = expected_coverage(n)
            u, u_min, u_max = mid_p(x, m, n)
            rows.append({"arm": c["arm"], "split": c["split"], "cal": c["cal"], "test": c["test"], "target": name,
                         "n": n, "m": m, "x": x, "E": e, "u": u, "low_reachable": u_min < 0.05,
                         "high_reachable": u_max > 0.95})
            e_all.append(e)
            o_all.append(x / m)
        summary.append({"arm": c["arm"], "split": c["split"], "cal": c["cal"], "test": c["test"],
                        "mean_E": float(np.mean(e_all)), "observed": float(np.mean(o_all))})
    pooled = {}
    for a in dict.fromkeys(c["arm"] for c in cells):
        r = [x for x in rows if x["arm"] == a]
        expected, observed = [], []
        for name in names:
            rt = [x for x in r if x["target"] == name]
            m = sum(x["m"] for x in rt)
            expected.append(sum(x["E"] * x["m"] for x in rt) / m)
            observed.append(sum(x["x"] for x in rt) / m)
        pooled[a] = {"expected": float(np.mean(expected)), "observed": float(np.mean(observed)),
                     "mean_u": float(np.mean([x["u"] for x in r]))}
    u = np.array([x["u"] for x in rows])
    low, high = [x for x in rows if x["u"] < 0.05], [x for x in rows if x["u"] > 0.95]
    return {"n_cells": len(rows), "mean_u": float(u.mean()), "in_band": bool(0.40 <= u.mean() <= 0.60),
            "low_share": len(low) / len(rows), "high_share": len(high) / len(rows),
            "low_reachable": sum(x["low_reachable"] for x in rows), "high_reachable": sum(x["high_reachable"] for x in rows),
            "low_cells": low, "high_cells": high, "cells": summary, "pooled": pooled, "rows": rows}


def logit(p):
    p = min(max(float(p), CLAMP), 1 - CLAMP)
    return math.log(p / (1 - p))


def pooling_stats(files, cols, names):
    """Why pooled PR-AUC falls below the split mean: per split score scale, and the pool after rank transforming."""
    splits, per_split, median_neg, clamped = [], [], [], []
    scores_all, labels_all, percent_all = [], [], []
    raw_clamped = 0
    for split, f in zip(arms.SPLITS, files):
        outer = f["role"] == "outer"
        s = f["scores"][outer][:, cols].astype(np.float64)
        y = f["labels"][outer][:, cols]
        raw_clamped += int(((s <= CLAMP) | (s >= 1 - CLAMP)).sum())
        per_split.append(macro_pr_auc(y, s, range(len(cols))))
        neg_logits = []
        for j in range(len(cols)):
            neg, pos = np.median(s[y[:, j] == 0, j]), np.median(s[y[:, j] == 1, j])
            for kind, v in (("neg", neg), ("pos", pos)):
                if v <= CLAMP or v >= 1 - CLAMP:
                    clamped.append((f"S{split}", names[j], kind, float(v)))
            neg_logits.append(logit(neg))
        median_neg.append(neg_logits)
        splits.append({"split": split, "params": json.loads(str(f["params"])), "best_epoch": int(f["best_epoch"]),
                       "neg_median_logit_mean": float(np.mean(neg_logits))})
        scores_all.append(s)
        labels_all.append(y)
        percent_all.append(np.column_stack([rankdata(s[:, j], method="average") / len(s) for j in range(len(cols))]))
    s, y, pc = np.concatenate(scores_all), np.concatenate(labels_all), np.concatenate(percent_all)
    pooled = macro_pr_auc(y, s, range(len(cols)))
    rank_pooled = macro_pr_auc(y, pc, range(len(cols)))
    mean_splits = float(np.mean(per_split))
    loss = mean_splits - pooled
    share = None if loss <= 0 else (rank_pooled - pooled) / loss
    median_neg = np.array(median_neg)
    return {"splits": splits, "per_split": per_split, "pooled": pooled, "mean_splits": mean_splits,
            "rank_pooled": rank_pooled, "S": share, "ranges": (median_neg.max(0) - median_neg.min(0)).tolist(),
            "raw_clamped": raw_clamped, "clamped_medians": clamped,
            "clamped_neg_targets": sorted({t for _, t, kind, _ in clamped if kind == "neg"})}


def ratio_interval(r_unweighted, r_class_weights, keep):
    a, b = np.array(r_unweighted)[keep], np.array(r_class_weights)[keep]
    rng = np.random.default_rng(POOLING_SEED)
    values = []
    for _ in range(1000):
        i = rng.integers(0, len(a), size=len(a))
        values.append(a[i].mean() / b[i].mean())
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def pooling_reading(stats, names, which):
    """Whether class weights' cap explains the pooling loss, with or without statements whose median was clamped."""
    excluded = set(stats["class_weights"]["clamped_neg_targets"]) | set(stats["unweighted"]["clamped_neg_targets"])
    if which == "with":
        keep = np.ones(len(names), bool)
        keep_arm = {a: keep for a in arms.ARMS}
    else:
        keep = np.array([t not in excluded for t in names])
        keep_arm = {a: np.array([t not in stats[a]["clamped_neg_targets"] for t in names]) for a in arms.ARMS}
    spread = {a: float(np.array(stats[a]["ranges"])[keep_arm[a]].mean()) for a in arms.ARMS}
    low, high = ratio_interval(stats["unweighted"]["ranges"], stats["class_weights"]["ranges"], keep)
    comparable = low <= 1 <= high
    s_cw, s_uw = stats["class_weights"]["S"], stats["unweighted"]["S"]
    leg1 = s_cw is not None and 0.75 <= s_cw <= 1
    leg2 = spread["class_weights"] == max(spread.values()) and not comparable
    caps = [sp["params"]["c_k"] for sp in stats["class_weights"]["splits"]]
    if len(set(caps)) < 4:
        leg3 = "not evaluable"
    else:
        v = [stats["class_weights"]["splits"][i]["neg_median_logit_mean"] for i in np.argsort(caps)]
        leg3 = "rises" if all(v[i] < v[i + 1] for i in range(3)) else "does not rise"
    refuted = s_cw is not None and s_cw <= 0.25
    not_whole = s_uw is not None and s_uw >= 0.75 and comparable
    supported = leg1 and leg2 and leg3 in ("rises", "not evaluable")
    reading = ("refuted entirely" if refuted else "refuted as the whole story" if not_whole
               else "supported" if supported else "not resolved")
    return {"D": spread, "ratio_interval": [low, high], "comparable": comparable, "n_statements": int(keep.sum()),
            "excluded": sorted(excluded) if which == "without" else [], "leg1": leg1, "leg2": leg2, "leg3": leg3,
            "reading": reading}


def pooling(oof_dir):
    files = {a: load_arm(oof_dir, a) for a in arms.ARMS}
    cols, names = target_columns(files[arms.ARMS[0]])
    stats = {a: pooling_stats(files[a], cols, names) for a in arms.ARMS}
    return {"targets": names, "arms": stats, "with_clamped": pooling_reading(stats, names, "with"),
            "without_clamped": pooling_reading(stats, names, "without")}


def shared_settings(params):
    return tuple(params[k] for k in ("max_lr", "weight_decay", "dropout"))


def search_overlap(trials_by_arm):
    """For one split: how often the four arms' searches tried the same shared settings, and whether their picks coincide."""
    n = min(len(v) for v in trials_by_arm.values())
    shared = {a: [shared_settings(t["params"]) for t in v[:n]] for a, v in trials_by_arm.items()}
    pairs = list(itertools.combinations(arms.ARMS, 2))

    def count(lo, hi):
        return {"trials": hi - lo, "all_four": sum(len({shared[a][i] for a in arms.ARMS}) == 1 for i in range(lo, hi)),
                "pairs": sum(shared[a][i] == shared[b][i] for i in range(lo, hi) for a, b in pairs),
                "pairs_of": 6 * (hi - lo)}

    selected = {a: max(v, key=lambda t: (t["best_metric"], -t["trial"])) for a, v in trials_by_arm.items()}
    flags = []
    for a, b in pairs:
        pa, pb = selected[a]["params"], selected[b]["params"]
        flag = None
        if shared_settings(pa) == shared_settings(pb):
            flag = "same_model" if arms.is_off(a, pa) and arms.is_off(b, pb) else "shared_point"
        flags.append({"arms": [a, b], "trials": [selected[a]["trial"], selected[b]["trial"]], "flag": flag})
    return {"n_trials": n, "all": count(0, n), "trials_10_19": count(10, n) if n > 10 else None,
            "selected": {a: selected[a]["trial"] for a in arms.ARMS}, "selected_pairs": flags}


def off_setting_pairs(trials):
    """Each weighted arm's trial at its off value against the unweighted trial with the same shared settings."""
    unweighted = [t for t in trials if t["arm"] == "unweighted"]
    rows = []
    for t in trials:
        if t["arm"] == "unweighted" or not arms.is_off(t["arm"], t["params"]):
            continue
        partners = [u for u in unweighted if u["split"] == t["split"]
                    and shared_settings(u["params"]) == shared_settings(t["params"])]
        if not partners:
            rows.append({"arm": t["arm"], "split": t["split"], "trial": t["trial"], "partner": None,
                         "result": "no partner"})
            continue
        ref = min(partners, key=lambda u: u["trial"])
        same = ([h["train_loss"] for h in t["history"]] == [h["train_loss"] for h in ref["history"]]
                and [h["pr_auc"] for h in t["history"]] == [h["pr_auc"] for h in ref["history"]]
                and t["best_epoch"] == ref["best_epoch"])
        rows.append({"arm": t["arm"], "split": t["split"], "trial": t["trial"], "partner": ref["trial"],
                     "result": "identical" if same else "different", "best_epochs": [t["best_epoch"], ref["best_epoch"]]})
    return rows


def seed_spread(outer_by_arm, pooled_gap, split1_gap):
    """Outer PR-AUC of the top two arms refitted at seeds 1 to 5, and whether their gaps lie inside that spread."""
    summary = {}
    for a, values in outer_by_arm.items():
        v = np.array(values)
        summary[a] = {"seeds_1_5": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                      "range": float(v.max() - v.min())}
    spread = max(s["range"] for s in summary.values())
    gaps = {"pooled": pooled_gap, "S1": split1_gap}
    return {"summary": summary, "larger_range": spread, "gaps": gaps,
            "reading": {g: "inside the spread" if abs(v) < spread else "outside the spread" for g, v in gaps.items()}}


def per_split_mcc(oof_dir, pair):
    """Macro MCC as the mean of each split's value, beside the pooled one."""
    out = {}
    for a in pair:
        files = load_arm(oof_dir, a)
        cols, _ = target_columns(files)
        values = []
        for f in files:
            inner, outer = f["role"] == "inner", f["role"] == "outer"
            t = [comparators.mcc_threshold(f["scores"][inner, c], f["labels"][inner, c]) for c in cols]
            predicted = f["scores"][outer][:, cols].astype(np.float64) >= np.asarray(t)
            y = f["labels"][outer][:, cols]
            values.append(float(np.mean([matthews_corrcoef(y[:, j], predicted[:, j].astype(np.int8))
                                         for j in range(len(cols))])))
        out[a] = {"mean_of_splits": float(np.mean(values)), "per_split": values}
    return out


# where each threshold sits in the gap between the inner score it was set on and the next lower one
CUT_PLACEMENTS = ("at the score", "just above the lower score", "halfway")


def cut_placements(oof_dir, pair):
    """Macro MCC on the pooled outer pairs with each threshold placed three ways in its gap."""
    out = {}
    for a in pair:
        files = load_arm(oof_dir, a)
        cols, _ = target_columns(files)
        predicted, labels = {p: [] for p in CUT_PLACEMENTS}, []
        for f in files:
            inner, outer = f["role"] == "inner", f["role"] == "outer"
            t, lower = [], []
            for c in cols:
                x = f["scores"][inner, c].astype(np.float64)
                t.append(comparators.mcc_threshold(x, f["labels"][inner, c]))
                below = x[x < t[-1]]
                lower.append(below.max() if len(below) else -np.inf)
            t, lower = np.array(t), np.array(lower)
            s = f["scores"][outer][:, cols].astype(np.float64)
            predicted["at the score"].append(s >= t)
            predicted["just above the lower score"].append(s > lower)
            predicted["halfway"].append(s >= np.where(np.isfinite(lower), (t + lower) / 2, t))
            labels.append(f["labels"][outer][:, cols])
        y = np.concatenate(labels)
        out[a] = {p: float(np.mean([matthews_corrcoef(y[:, j], np.concatenate(v)[:, j].astype(np.int8))
                                    for j in range(len(cols))])) for p, v in predicted.items()}
    return out
