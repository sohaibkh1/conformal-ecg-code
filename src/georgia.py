import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from . import comparators, conformal, evaluate, resample

# the six rare statements with a SNOMED CT counterpart and enough positives in Georgia
SNOMED_CODE = {
    "LAO/LAE": "67741000119109",
    "ISCIN": "425419005",
    "LPFB": "445211001",
    "ISCLA": "425623009",
    "RVH": "89792004",
    "LNGQT": "111975006",
}
STATEMENTS = tuple(SNOMED_CODE)
# LNGQT is far more common in Georgia than in PTB-XL, so macros are also given without it
WITHOUT_LNGQT = tuple(s for s in STATEMENTS if s != "LNGQT")
SHORT_SAMPLES = 2500
BOOTSTRAP_SEED = 20261109
N_BOOTSTRAP = 1000


def list_headers(georgia_dir):
    """Every header under georgia/, as (record name, path), sorted by name."""
    root = Path(georgia_dir).expanduser()
    headers = sorted((root / "georgia").rglob("*.hea"), key=lambda p: p.relative_to(root).as_posix())
    return [(p.relative_to(root).with_suffix("").as_posix(), p) for p in headers]


def label_table(georgia_dir):
    """One row per record: its length and a 0 or 1 for each of the six statements."""
    rows = []
    for record, path in list_headers(georgia_dir):
        header = resample.parse_header(path.read_text(encoding="utf-8"))
        row = {"record": record, "n_samples": header["n_samples"]}
        for statement, code in SNOMED_CODE.items():
            row[statement] = int(code in header["dx"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_signals(georgia_dir):
    """Ten second records converted to 100 Hz, with the records left out and why."""
    arrays, records, excluded, flat = [], [], [], []
    n_short = 0
    for record, path in list_headers(georgia_dir):
        n_samples = resample.signal_layout(path)["n_samples"]
        # five second records are dropped, not padded
        if n_samples == SHORT_SAMPLES:
            n_short += 1
            continue
        array, quality = resample.convert(path)
        if quality["flat_leads"]:
            flat.append({"record": record, "leads": quality["flat_leads"]})
        if array is None:
            excluded.append({"record": record, "invalid_per_lead": quality["invalid_per_lead"]})
            continue
        arrays.append(array)
        records.append(record)
    return np.stack(arrays), records, {"short": n_short, "excluded": excluded, "flat": flat}


def flatten(fig, flagged_any18, without_lngqt):
    out = {"flagged_any18": flagged_any18, "flagged_any6": fig["flagged_any"]}
    for group in evaluate.RULES + ("model",):
        for metric, values in fig[group].items():
            out[f"{group}.{metric}"] = values
            out[f"{group}.{metric}.macro6"] = float(values.mean())
            out[f"{group}.{metric}.macro5"] = float(values[without_lngqt].mean())
    return out


def describe(names, scores, y, layer, marginal, rule, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Georgia figures for the frozen rules; scores cover the 18 statements, y the six mapped ones."""
    sets18 = {"layer": conformal.apply(layer, scores), "marginal": conformal.apply(marginal, scores),
              "probability": comparators.probability_apply(rule, scores)}
    # row major order keeps the column sums identical to the cluster run
    y = np.ascontiguousarray(y, dtype=bool)
    six = [list(names).index(s) for s in STATEMENTS]
    without_lngqt = [STATEMENTS.index(s) for s in WITHOUT_LNGQT]
    sets = {name: codes[:, six] for name, codes in sets18.items()}
    s = scores[:, six]
    rule6 = dataclasses.replace(rule, statements=STATEMENTS, a=rule.a[six], b=rule.b[six],
                                t_raw=rule.t_raw[six], p_t=rule.p_t[six], w=rule.w[six])
    fig = evaluate.figures(sets, s, y, rule6)
    if fig is None:
        raise RuntimeError("a statement lacks a class or a rule makes no automated decision")
    flagged18 = conformal.flagged(sets18["layer"]).any(axis=1)
    observed = flatten(fig, float(flagged18.mean()), without_lngqt)

    # Georgia has no patient identifier, so the bootstrap resamples records
    rng = np.random.default_rng(seed)
    n = len(y)
    draws, redraws = [], 0
    while len(draws) < n_bootstrap:
        rows = rng.integers(0, n, size=n)
        resampled = evaluate.figures(sets, s, y, rule6, rows)
        if resampled is None:
            redraws += 1
            if redraws > n_bootstrap:
                raise RuntimeError(f"more than {n_bootstrap} redraws")
            continue
        draws.append(flatten(resampled, float(flagged18[rows].mean()), without_lngqt))
    interval = {}
    for key in observed:
        low, high = evaluate.percentile_interval(np.array([d[key] for d in draws]))
        interval[key] = [np.asarray(low).tolist(), np.asarray(high).tolist()]

    per_statement = []
    for j, statement in enumerate(STATEMENTS):
        n_pos = int(y[:, j].sum())
        row = {"statement": statement, "positives_scored": n_pos, "negatives_scored": int(len(y) - n_pos)}
        for r in evaluate.RULES:
            codes = sets[r][:, j]
            covered = int(((codes != conformal.NO) & y[:, j]).sum())
            covered_yes = int((conformal.contains_yes(codes) & y[:, j]).sum())
            row[r] = {metric: float(fig[r][metric][j]) for metric in evaluate.RULE_METRICS}
            row[r]["coverage_count"] = [covered, n_pos]
            row[r]["coverage_yes_count"] = [covered_yes, n_pos]
            row[r]["coverage_cp"] = list(evaluate.clopper_pearson(covered, n_pos))
            row[r]["coverage_yes_cp"] = list(evaluate.clopper_pearson(covered_yes, n_pos))
            row[r]["flagged_records"] = int(conformal.flagged(codes).sum())
            row[r]["ci"] = {metric: [interval[f"{r}.{metric}"][0][j], interval[f"{r}.{metric}"][1][j]]
                            for metric in evaluate.RULE_METRICS}
        row["model"] = {metric: float(fig["model"][metric][j]) for metric in fig["model"]}
        row["model"]["ci"] = {metric: [interval[f"model.{metric}"][0][j], interval[f"model.{metric}"][1][j]]
                              for metric in fig["model"]}
        per_statement.append(row)

    macros = {key: {"value": value, "ci": interval[key]} for key, value in observed.items()
              if not isinstance(value, np.ndarray)}
    return {"records_scored": int(len(y)), "statements": list(STATEMENTS), "without_lngqt": list(WITHOUT_LNGQT),
            "per_statement": per_statement, "macros_and_shares": macros,
            "bootstrap": {"n_bootstrap": n_bootstrap, "seed": seed, "unit": "record", "redraws": redraws}}
