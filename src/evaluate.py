import dataclasses
import math
from fractions import Fraction

import numpy as np
from scipy.stats import beta, rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from . import comparators, conformal
from .data import fifth_percentile

RULES = ("layer", "marginal", "probability")
RULE_METRICS = ("coverage", "coverage_yes", "abstention", "selective_risk", "negative_coverage",
                "negatives_not_yes")
BOOTSTRAP_SEED = 20261105
PERMUTATION_SEED = 20261105
RESPLIT_SEED = 20261106
N_BOOTSTRAP = 1000
N_PERMUTATIONS = 1_000_000
N_RESPLITS = 100
MAX_RESPLIT_DRAWS = 10_000
MIN_POSITIVES = 9
MAX_MISSES = 4
H1_BOUND = 0.80
H3_RISK_MARGIN = 0.01
A4_LINE = 0.5
P_LINE = 0.05
# operating points for the risk and coverage curves
ALPHA_GRID = ((0.05, 0.005), (0.10, 0.01), (0.15, 0.015), (0.20, 0.02), (0.30, 0.03), (0.40, 0.04),
              (0.50, 0.05))
BAND_SHARES = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def load_scores(path, names):
    """Saved scores for the named statements, with labels and patient ids."""
    with np.load(path) as z:
        columns = [list(z["statements"]).index(name) for name in names]
        return (z["scores"][:, columns].astype(np.float64), z["labels"][:, columns].astype(bool),
                z["patient_id"], z["ecg_id"])


def rule_stats(sets, y):
    """Per statement figures for one rule, and its count of automated decisions."""
    pos, neg = y, ~y
    n_pos, n_neg = pos.sum(0), neg.sum(0)
    automated = (sets == conformal.YES) | (sets == conformal.NO)
    wrong = ((sets == conformal.YES) & neg) | ((sets == conformal.NO) & pos)
    n_automated = automated.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = {
            # a positive is covered unless the rule answers "no"
            "coverage": ((sets != conformal.NO) & pos).sum(0) / n_pos,
            "coverage_yes": (conformal.contains_yes(sets) & pos).sum(0) / n_pos,
            "abstention": conformal.flagged(sets).mean(0),
            "selective_risk": wrong.sum(0) / n_automated,
            "negative_coverage": (conformal.contains_no(sets) & neg).sum(0) / n_neg,
            "negatives_not_yes": ((sets != conformal.YES) & neg).sum(0) / n_neg,
        }
    return stats, n_automated


def mcc(predicted, y):
    tp = float((predicted & y).sum())
    fp = float((predicted & ~y).sum())
    fn = float((~predicted & y).sum())
    tn = float((~predicted & ~y).sum())
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator > 0 else 0.0


def model_stats(s, y, rule):
    p = comparators.platt_map(rule.a, rule.b, s)
    m = s.shape[1]
    return {
        "pr_auc": np.array([average_precision_score(y[:, j], s[:, j]) for j in range(m)]),
        "mcc": np.array([mcc(p[:, j] >= rule.p_t[j], y[:, j]) for j in range(m)]),
        "brier": ((p - y) ** 2).mean(0),
    }


def figures(sets, s, y, rule, rows=None):
    """Every per statement figure on the given rows, or None when a figure is undefined."""
    if rows is not None:
        sets = {name: codes[rows] for name, codes in sets.items()}
        s, y = s[rows], y[rows]
    n_pos = y.sum(0)
    if (n_pos == 0).any() or (n_pos == len(y)).any():
        return None
    out = {}
    for name, codes in sets.items():
        stats, n_automated = rule_stats(codes, y)
        if (n_automated == 0).any():
            return None
        out[name] = stats
    out["model"] = model_stats(s, y, rule)
    out["flagged_any"] = float(conformal.flagged(sets["layer"]).any(axis=1).mean())
    return out


def spearman_rho(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


def flatten(fig):
    """The figures as one flat dict, with macro averages and the H2 and H3 quantities."""
    out = {"flagged_any": fig["flagged_any"]}
    for group in RULES + ("model",):
        for metric, values in fig[group].items():
            out[f"{group}.{metric}"] = values
            out[f"{group}.{metric}.macro"] = float(values.mean())
    out["h3.gain"] = out["layer.coverage.macro"] - out["probability.coverage.macro"]
    out["h3.risk"] = out["layer.selective_risk.macro"] - out["probability.selective_risk.macro"]
    out["h2.rho"] = spearman_rho(fig["layer"]["abstention"], fig["model"]["pr_auc"])
    return out


def patient_rows(patient_id):
    """Row order and offsets for turning a draw of patients into rows."""
    _, inverse = np.unique(patient_id, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, starts, counts


def rows_of(drawn_patients, order, starts, counts):
    c = counts[drawn_patients]
    offsets = np.repeat(starts[drawn_patients] - np.concatenate([[0], np.cumsum(c)[:-1]]), c)
    return order[np.arange(c.sum()) + offsets]


def bootstrap(sets, s, y, patient_id, rule, n_resamples=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Patient bootstrap. All quantities share one stream, so differences are paired."""
    order, starts, counts = patient_rows(patient_id)
    n_patients = len(counts)
    rng = np.random.default_rng(seed)
    draws, redraws = [], 0
    while len(draws) < n_resamples:
        rows = rows_of(rng.integers(0, n_patients, size=n_patients), order, starts, counts)
        fig = figures(sets, s, y, rule, rows)
        # an undefined resample is drawn again
        if fig is None:
            redraws += 1
            if redraws > n_resamples:
                raise RuntimeError(f"more than {n_resamples} redraws")
            continue
        draws.append(flatten(fig))
    return {k: np.array([d[k] for d in draws]) for k in draws[0]}, redraws


def percentile_interval(values):
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return low, high


def clopper_pearson(k, n):
    low = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return low, high


def patient_level(sets, y, patient_id):
    """Per statement: patients with a positive record, and how many have all of them covered."""
    out = []
    for j in range(y.shape[1]):
        pos = np.flatnonzero(y[:, j])
        patients = np.unique(patient_id[pos])
        covered = covered_yes = 0
        for patient in patients:
            rows = pos[patient_id[pos] == patient]
            covered += bool((sets[rows, j] != conformal.NO).all())
            covered_yes += bool(conformal.contains_yes(sets[rows, j]).all())
        out.append({"patients": int(len(patients)), "coverage": int(covered), "coverage_yes": int(covered_yes)})
    return out


def spearman_test(x, y, n_permutations=N_PERMUTATIONS, seed=PERMUTATION_SEED):
    """One sided test that rho is negative, with a permutation p value beside the t approximation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    result = spearmanr(x, y, alternative="less")
    rho, p = float(result[0]), float(result[1])
    rx, ry = rankdata(x), rankdata(y)
    xc = rx - rx.mean()
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_permutations:
        k = min(100_000, n_permutations - done)
        permuted = rng.permuted(np.tile(ry, (k, 1)), axis=1)
        centred = permuted - permuted.mean(1, keepdims=True)
        rho_permuted = (centred * xc).sum(1) / np.sqrt((centred * centred).sum(1) * (xc * xc).sum())
        hits += int((rho_permuted <= rho + 1e-12).sum())
        done += k
    return {"rho": rho, "p_t": p, "p_perm": hits / n_permutations,
            "ties_abstention": int(len(x) - len(np.unique(x))),
            "ties_pr_auc": int(len(y) - len(np.unique(y))),
            "sides_disagree": bool((p < P_LINE) != (hits / n_permutations < P_LINE))}


def misses(coverage_yes, n_calibration):
    """A statement misses when its coverage is under the 5th percentile its calibration count allows."""
    floor = np.array([fifth_percentile(int(n)) for n in n_calibration])
    return np.asarray(coverage_yes) < floor, floor


def curves(names, s9, y9, s10, y10, rule):
    """Each rule refitted on fold 9 over a grid of settings and applied to fold 10."""
    out = {"layer": [], "marginal": [], "band": []}

    def summary(sets):
        stats, n_automated = rule_stats(sets, y10)
        defined = n_automated > 0
        return {"abstention_macro": float(stats["abstention"].mean()),
                "selective_risk_macro": float(np.nanmean(np.where(defined, stats["selective_risk"], np.nan))),
                "selective_risk_undefined": [n for n, ok in zip(names, defined) if not ok],
                "coverage_macro": float(stats["coverage"].mean())}

    for alpha_pos, alpha_neg in ALPHA_GRID:
        layer = conformal.fit(s9, y9, names, alpha_pos=alpha_pos, alpha_neg=alpha_neg)
        out["layer"].append({"alpha_pos": alpha_pos, "alpha_neg": alpha_neg,
                             "uncalibrated_pos": [n for n, ok in zip(names, layer.calibrated_pos) if not ok],
                             **summary(conformal.apply(layer, s10))})
        marginal = comparators.marginal_fit(s9, y9, names, alpha=alpha_pos)
        out["marginal"].append({"alpha": alpha_pos,
                                "uncalibrated": [n for n, ok in zip(names, marginal.calibrated_pos) if not ok],
                                **summary(conformal.apply(marginal, s10))})
    p9 = comparators.platt_map(rule.a, rule.b, s9)
    for share in BAND_SHARES:
        count = math.ceil(Fraction(str(share)) * len(s9))
        w = np.array([comparators.band_width(p9[:, j], rule.p_t[j], count) for j in range(len(names))])
        widened = dataclasses.replace(rule, w=w)
        out["band"].append({"share": share, "count": count,
                            **summary(comparators.probability_apply(widened, s10))})
    return out


def fit_rules(s, y, names):
    layer = conformal.fit(s, y, names)
    marginal = comparators.marginal_fit(s, y, names)
    rule = comparators.probability_fit(s, y, names, comparators.layer_flagged_counts(layer, s))
    return layer, marginal, rule


def resplits(names, s9, y9, patient9, s10, y10, patient10, n_splits=N_RESPLITS,
             max_draws=MAX_RESPLIT_DRAWS, seed=RESPLIT_SEED):
    """Split folds 9 and 10 in half by patient, fit on one half and evaluate on the other."""
    s, y = np.concatenate([s9, s10]), np.concatenate([y9, y10])
    patient_id = np.concatenate([patient9, patient10])
    patients, inverse = np.unique(patient_id, return_inverse=True)
    n_patients = len(patients)
    rng = np.random.default_rng(seed)
    accepted, rejected_floor, rejected_fit, draws = [], 0, 0, 0
    while len(accepted) < n_splits:
        if draws >= max_draws:
            raise RuntimeError(f"{len(accepted)} splits accepted after {max_draws} draws")
        draws += 1
        permutation = rng.permutation(n_patients)
        in_calibration = np.zeros(n_patients, bool)
        in_calibration[permutation[:n_patients // 2]] = True
        cal = in_calibration[inverse]
        n_cal, n_test = y[cal].sum(0), y[~cal].sum(0)
        # every statement needs enough positives on both sides
        if (n_cal < MIN_POSITIVES).any() or (n_test < MIN_POSITIVES).any():
            rejected_floor += 1
            continue
        try:
            layer, marginal, rule = fit_rules(s[cal], y[cal], names)
        except ValueError:
            rejected_fit += 1
            continue
        s_test, y_test = s[~cal], y[~cal]
        sets = {"layer": conformal.apply(layer, s_test), "marginal": conformal.apply(marginal, s_test),
                "probability": comparators.probability_apply(rule, s_test)}
        row = {"draw": draws, "n_cal_pos": n_cal.tolist(), "n_test_pos": n_test.tolist(),
               "cal_patients": int(in_calibration.sum()),
               "flagged_any": float(conformal.flagged(sets["layer"]).any(axis=1).mean())}
        for name, codes in sets.items():
            stats, n_automated = rule_stats(codes, y_test)
            for metric in ("coverage", "coverage_yes", "abstention"):
                row[f"{name}.{metric}.macro"] = float(stats[metric].mean())
            row[f"{name}.selective_risk.macro"] = float(
                np.nanmean(np.where(n_automated > 0, stats["selective_risk"], np.nan)))
        missed, _ = misses(rule_stats(sets["layer"], y_test)[0]["coverage_yes"], n_cal)
        row["misses"] = int(missed.sum())
        accepted.append(row)
    keys = [k for k in accepted[0] if k.endswith(".macro") or k in ("misses", "flagged_any")]
    summary = {k: {"mean": float(np.mean([a[k] for a in accepted])),
                   "p2.5": float(np.percentile([a[k] for a in accepted], 2.5)),
                   "p97.5": float(np.percentile([a[k] for a in accepted], 97.5))} for k in keys}
    n_missed = np.array([a["misses"] for a in accepted])
    return {"seed": seed, "accepted": len(accepted), "draws": draws, "rejected_floor": rejected_floor,
            "rejected_fit": rejected_fit, "summary": summary,
            "misses_hist": np.bincount(n_missed).tolist(), "misses_p95": float(np.percentile(n_missed, 95)),
            "splits": accepted}


def evaluate(names, s9, y9, patient9, s10, y10, patient10, layer, marginal, rule,
             n_bootstrap=N_BOOTSTRAP, n_permutations=N_PERMUTATIONS, n_resplits=N_RESPLITS):
    """The fold 10 evaluation of the three frozen rules, from saved scores."""
    sets = {"layer": conformal.apply(layer, s10), "marginal": conformal.apply(marginal, s10),
            "probability": comparators.probability_apply(rule, s10)}
    fig = figures(sets, s10, y10, rule)
    if fig is None:
        raise RuntimeError("a statement lacks a class or a rule makes no automated decision")
    observed = flatten(fig)
    resampled, redraws = bootstrap(sets, s10, y10, patient10, rule, n_bootstrap)
    interval = {k: [x.tolist() if isinstance(x, np.ndarray) else float(x) for x in percentile_interval(v)]
                for k, v in resampled.items()}

    n9 = y9.sum(0)
    missed, floor = misses(fig["layer"]["coverage_yes"], n9)
    spearman = spearman_test(fig["layer"]["abstention"], fig["model"]["pr_auc"], n_permutations)
    h1_upper = interval["marginal.coverage.macro"][1]
    count_passes = bool(int(missed.sum()) <= MAX_MISSES)
    rho_passes = bool(spearman["p_t"] < P_LINE)
    gain_low, risk_high = interval["h3.gain"][0], interval["h3.risk"][1]

    by_patient = {name: patient_level(codes, y10, patient10) for name, codes in sets.items()}
    statements = []
    for j, name in enumerate(names):
        row = {"statement": name, "positives_fold9": int(n9[j]), "positives_fold10": int(y10[:, j].sum()),
               "fifth_percentile": float(floor[j]), "miss": bool(missed[j]),
               "flagged_records": int(conformal.flagged(sets["layer"][:, j]).sum())}
        for r in RULES:
            for metric in RULE_METRICS:
                key = f"{r}.{metric}"
                row[key] = [float(fig[r][metric][j]), interval[key][0][j], interval[key][1][j]]
            p = by_patient[r][j]
            row[f"{r}.patient"] = {
                "patients": p["patients"],
                "coverage": [p["coverage"], *clopper_pearson(p["coverage"], p["patients"])],
                "coverage_yes": [p["coverage_yes"], *clopper_pearson(p["coverage_yes"], p["patients"])]}
        for metric in ("pr_auc", "mcc", "brier"):
            key = f"model.{metric}"
            row[key] = [float(fig["model"][metric][j]), interval[key][0][j], interval[key][1][j]]
        statements.append(row)

    macro = {k: [observed[k], *interval[k]] for k in observed if k.endswith(".macro")}
    return {
        "seeds": {"bootstrap": BOOTSTRAP_SEED, "permutation": PERMUTATION_SEED, "resplits": RESPLIT_SEED},
        "n_bootstrap": n_bootstrap, "redraws": redraws,
        "records": int(len(y10)), "patients": int(len(np.unique(patient10))),
        # H1: marginal conformal undercovers the rare positives
        "H1": {"marginal_coverage_macro": macro["marginal.coverage.macro"], "upper": h1_upper,
               "bound": H1_BOUND, "holds": bool(h1_upper < H1_BOUND),
               "layer_coverage_macro": macro["layer.coverage.macro"],
               "marginal_coverage_yes_macro": macro["marginal.coverage_yes.macro"]},
        # H2: few statements under their floor, and abstention falls as PR-AUC rises
        "H2": {"misses": int(missed.sum()), "missed": [n for n, m in zip(names, missed) if m],
               "k": MAX_MISSES, "count_clause": count_passes, "spearman": spearman,
               "rho_interval": interval["h2.rho"], "rho_clause": rho_passes,
               "holds": bool(count_passes and rho_passes)},
        # H3: the layer covers more than the probability rule at little added risk
        "H3": {"gain": [observed["h3.gain"], *interval["h3.gain"]],
               "added_risk": [observed["h3.risk"], *interval["h3.risk"]], "margin": H3_RISK_MARGIN,
               "holds": bool(gain_low > 0 and risk_high < H3_RISK_MARGIN)},
        # A4: share of records flagged for at least one statement
        "A4": {"flagged_any": [observed["flagged_any"], *interval["flagged_any"]], "line": A4_LINE,
               "fires": bool(observed["flagged_any"] > A4_LINE)},
        "macro": macro, "statements": statements,
        "curves": curves(names, s9, y9, s10, y10, rule),
        "resplits": resplits(names, s9, y9, patient9, s10, y10, patient10, n_resplits) if n_resplits else None,
    }


CHANGED_SETS_LIMIT = Fraction(1, 100)
COVERAGE_CHANGE_LIMIT = Fraction(1, 100)


def conversion_agreement(layer, s100, s500, y, in_calibration, excluded, mapped):
    """Changes in the layer's sets when 100 Hz scores are replaced by scores of converted 500 Hz records."""
    names = list(layer.statements)
    s = conformal.check_scores(s100)
    calibration = np.asarray(in_calibration, dtype=bool)[:, None]
    # calibration records lying exactly on a threshold flip at any change, so they are set aside
    on_pos = calibration & y & ((1.0 - s) == layer.q_pos)
    on_neg = calibration & ~y & (s == layer.q_neg)
    sets100, sets500 = conformal.apply(layer, s100), conformal.apply(layer, s500)
    keep = ~(on_pos | on_neg) & ~np.asarray(excluded, dtype=bool)[:, None]
    changed = sets100 != sets500

    changed_rows, changed_ok = [], True
    for j, name in enumerate(names):
        n_kept, n_changed = int(keep[:, j].sum()), int((changed[:, j] & keep[:, j]).sum())
        ok = n_changed <= CHANGED_SETS_LIMIT * n_kept
        changed_ok &= ok
        changed_rows.append({"statement": name, "kept_pairs": n_kept, "changed": n_changed,
                             "rate": n_changed / n_kept, "ok": bool(ok)})

    coverage_rows, macro100, macro500 = [], Fraction(0), Fraction(0)
    for j in mapped:
        pos = y[:, j] & keep[:, j]
        n_pos = int(pos.sum())
        covered100 = (sets100[:, j] != conformal.NO) & pos
        covered500 = (sets500[:, j] != conformal.NO) & pos
        macro100 += Fraction(int(covered100.sum()), n_pos)
        macro500 += Fraction(int(covered500.sum()), n_pos)
        coverage_rows.append({"statement": names[j], "positives": n_pos,
                              "coverage_100hz": int(covered100.sum()) / n_pos,
                              "coverage_500hz": int(covered500.sum()) / n_pos,
                              "net": int(covered500.sum()) - int(covered100.sum()),
                              "lost": int((covered100 & ~covered500).sum()),
                              "gained": int((~covered100 & covered500).sum())})
    change = (macro500 - macro100) / len(mapped)
    coverage_ok = abs(change) <= COVERAGE_CHANGE_LIMIT

    on_threshold = []
    for j in mapped:
        for side, mask in (("positive", on_pos), ("negative", on_neg)):
            for i in np.flatnonzero(mask[:, j] & ~np.asarray(excluded, dtype=bool)):
                on_threshold.append({"statement": names[j], "side": side, "row": int(i),
                                     "set_100hz": int(sets100[i, j]), "set_500hz": int(sets500[i, j]),
                                     "now_miss": bool(side == "positive" and sets500[i, j] == conformal.NO)})

    used = ~np.asarray(excluded, dtype=bool)
    auroc = [{"statement": names[j],
              "auroc_100hz": float(roc_auc_score(y[used, j], np.asarray(s100)[used, j])),
              "auroc_500hz": float(roc_auc_score(y[used, j], np.asarray(s500)[used, j]))} for j in mapped]
    return {"pass": bool(changed_ok and coverage_ok), "changed_ok": bool(changed_ok), "coverage_ok": bool(coverage_ok),
            "changed": changed_rows, "coverage": coverage_rows,
            "macro_coverage_change": float(change), "macro_coverage_change_exact": str(change),
            "on_threshold": on_threshold, "n_on_threshold_pos": int(on_pos.sum()),
            "n_on_threshold_neg": int(on_neg.sum()), "n_excluded_records": int(np.sum(excluded)), "auroc": auroc}
