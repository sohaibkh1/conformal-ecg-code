import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import decimate, resample, resample_poly

from . import conformal, resample as conversion

EDGE = 20
REGIONS = ("overall", "interior", "first20", "last20")
# a candidate reproduces the 100 Hz files when 999 in 1,000 interior samples are within one integer step
PASS_SHARE = (999, 1000)
GAIN_LIMIT, LAG_LIMIT, MAX_LAG = 0.01, 0.1, 3
HEADER_FIELDS = ("format", "gain", "baseline", "units", "adc_res", "adc_zero", "lead")
# a difference in these fields would explain a mismatch; the others are reported only
MECHANISM_FIELDS = ("format", "gain", "baseline", "units")

CANDIDATES = (
    ("C0", "linear-phase FIR", "the conversion used: resample_poly kaiser 5, padtype line", conversion.downsample),
    ("C1", "linear-phase FIR", "resample_poly default, padtype constant", lambda x: resample_poly(x, 1, 5, axis=0)),
    ("C2", "linear-phase FIR", "resample_poly hamming, padtype line",
     lambda x: resample_poly(x, 1, 5, axis=0, window="hamming", padtype="line")),
    ("C3", "linear-phase FIR", "decimate fir, zero phase", lambda x: decimate(x, 5, ftype="fir", axis=0)),
    ("C4", "FFT", "scipy.signal.resample, as wfdb resample_sig", lambda x: resample(x, conversion.N_SAMPLES_OUT, axis=0)),
    ("C5", "IIR", "decimate iir order 8, zero phase", lambda x: decimate(x, 5, axis=0)),
    ("C6", "none", "every fifth sample", lambda x: x[::5]),
)


def fold_records(release, fold=9):
    with open(Path(release) / "ptbxl_database.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(float(r["strat_fold"])) == fold]
    return [(int(float(r["ecg_id"])), r["filename_lr"], r["filename_hr"]) for r in rows]


def as_number(value, kind):
    # so that a gain written 1000 and one written 1000.0 agree
    try:
        return kind(value)
    except (TypeError, ValueError):
        return value


def lead_fields(header):
    out = []
    for s in header["signals"]:
        baseline = s["baseline"] if s["baseline"] is not None else s["adc_zero"]
        out.append({"format": s["format"], "gain": as_number(s["gain"], float), "baseline": as_number(baseline, int),
                    "units": s["units"], "adc_res": as_number(s["adc_res"], int),
                    "adc_zero": as_number(s["adc_zero"], int), "lead": s["lead"]})
    return out


def compare_headers(release, fold=9):
    """PTB-XL's 100 Hz headers against its 500 Hz headers, lead by lead, for one fold."""
    release = Path(release)
    records = fold_records(release, fold)
    differing = {k: [] for k in HEADER_FIELDS}
    values = {"100": {k: Counter() for k in HEADER_FIELDS}, "500": {k: Counter() for k in HEADER_FIELDS}}
    for ecg_id, low, high in records:
        h100 = conversion.parse_header((release / (low + ".hea")).read_text(encoding="utf-8"))
        h500 = conversion.parse_header((release / (high + ".hea")).read_text(encoding="utf-8"))
        f100, f500 = lead_fields(h100), lead_fields(h500)
        for k in HEADER_FIELDS:
            for i in range(conversion.N_LEADS):
                values["100"][k][f100[i][k]] += 1
                values["500"][k][f500[i][k]] += 1
            leads = [i for i in range(conversion.N_LEADS) if f100[i][k] != f500[i][k]]
            if leads:
                differing[k].append({"ecg_id": ecg_id, "leads": leads})
    return {"records": len(records), "differing": {k: len(v) for k, v in differing.items()},
            "mechanism": [k for k in MECHANISM_FIELDS if differing[k]],
            "values_100": {k: {str(a): b for a, b in v.most_common(6)} for k, v in values["100"].items()},
            "values_500": {k: {str(a): b for a, b in v.most_common(6)} for k, v in values["500"].items()}}


def refine_lag(r):
    """Peak of the cross correlation over lags -3 to 3, refined by a parabola through its neighbours."""
    k = int(np.argmax(r))
    if k == 0 or k == len(r) - 1:
        return float(k - MAX_LAG), True
    a, b, c = r[k - 1], r[k], r[k + 1]
    den = a - 2 * b + c
    return float(k - MAX_LAG + (0.0 if den == 0 else 0.5 * (a - c) / den)), False


def diagnose(reference_mv, header_paths):
    """Which downsampling method reproduces PTB-XL's own 100 Hz files, and the conversion's gain and lag."""
    # reference_mv holds the 100 Hz records in mV, header_paths the matching 500 Hz headers
    reference_uv = np.asarray(reference_mv, dtype=np.float64) * 1000.0
    reference = np.round(reference_uv)
    # the 100 Hz files store whole microvolts
    distance = float(np.abs(reference_uv - reference).max())
    n_out, n_leads = conversion.N_SAMPLES_OUT, conversion.N_LEADS
    regions = {"overall": slice(0, n_out), "interior": slice(EDGE, n_out - EDGE), "first20": slice(0, EDGE),
               "last20": slice(n_out - EDGE, n_out)}
    n_candidates = len(CANDIDATES)
    within = np.zeros((n_candidates, len(REGIONS), n_leads), np.int64)
    exact = np.zeros((n_candidates, len(REGIONS), n_leads), np.int64)
    total = np.zeros((len(REGIONS), n_leads), np.int64)
    largest = np.zeros((n_candidates, len(REGIONS), n_leads))
    sxy, syy = np.zeros(n_leads), np.zeros(n_leads)
    correlation = np.zeros((2 * MAX_LAG + 1, n_leads))
    interior = regions["interior"]
    excluded = []
    for i, path in enumerate(header_paths):
        digital, gain, baseline = conversion.read_record(path)
        quality = conversion.quality(digital)
        if quality["n_invalid"]:
            excluded.append({"record": Path(path).stem, "invalid_per_lead": quality["invalid_per_lead"]})
            continue
        x = (digital.astype(np.float64) - baseline) / gain * 1000.0
        y = reference[i]
        for ri, name in enumerate(REGIONS):
            total[ri] += regions[name].stop - regions[name].start
        for ci, (_, _, _, method) in enumerate(CANDIDATES):
            z = method(x)
            d = np.abs(np.round(z) - y)
            for ri, name in enumerate(REGIONS):
                part = d[regions[name]]
                within[ci, ri] += (part <= 1).sum(axis=0)
                exact[ci, ri] += (part == 0).sum(axis=0)
                largest[ci, ri] = np.maximum(largest[ci, ri], part.max(axis=0))
            if ci == 0:
                # gain and lag of the conversion used, each record lead centred on its interior mean
                xc = z[interior] - z[interior].mean(axis=0)
                yc = y[interior] - y[interior].mean(axis=0)
                sxy += (xc * yc).sum(axis=0)
                syy += (yc * yc).sum(axis=0)
                zc = z - z[interior].mean(axis=0)
                for j, k in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
                    correlation[j] += (zc[interior.start + k:interior.stop + k] * yc).sum(axis=0)
    candidates = []
    for ci, (cid, family, method, _) in enumerate(CANDIDATES):
        w, e, t = within[ci].sum(axis=1), exact[ci].sum(axis=1), total.sum(axis=1)
        candidates.append({"id": cid, "family": family, "method": method,
                           "pass": bool(int(w[1]) * PASS_SHARE[1] >= PASS_SHARE[0] * int(t[1])),
                           "within1": {n: int(w[ri]) for ri, n in enumerate(REGIONS)},
                           "exact": {n: int(e[ri]) for ri, n in enumerate(REGIONS)},
                           "total": {n: int(t[ri]) for ri, n in enumerate(REGIONS)},
                           "max_abs_diff": {n: float(largest[ci, ri].max()) for ri, n in enumerate(REGIONS)},
                           "per_lead_interior_within1": [int(v) for v in within[ci, 1]],
                           "per_lead_interior_total": [int(v) for v in total[1]],
                           "per_lead_interior_max": [float(v) for v in largest[ci, 1]]})
    gain = sxy / syy
    lags = [refine_lag(correlation[:, lead]) for lead in range(n_leads)]
    beyond = [conversion.LEADS[lead] for lead in range(n_leads)
              if abs(gain[lead] - 1) > GAIN_LIMIT or abs(lags[lead][0]) > LAG_LIMIT or lags[lead][1]]
    first = next((c for c in candidates if c["pass"]), None)
    if candidates[0]["pass"]:
        filter_reading = "filter ruled out as the cause: C0 passes"
    elif first is not None:
        filter_reading = f"filter family identified: {first['id']} ({first['family']}) is the first passing candidate"
    else:
        filter_reading = "no candidate passes"
    return {"filter_reading": filter_reading,
            "gain_lag_reading": "all leads within the limits" if not beyond else f"beyond a limit on {beyond}",
            "candidates": candidates,
            "gain_lag": {"gain": [float(v) for v in gain], "lag": [lag for lag, _ in lags],
                         "lag_at_edge": [edge for _, edge in lags], "correlation": correlation.tolist(),
                         "beyond": beyond, "gain_limit": GAIN_LIMIT, "lag_limit": LAG_LIMIT},
            "records": len(header_paths), "compared": len(header_paths) - len(excluded), "excluded": excluded,
            "reference_max_distance_uv": distance}


def describe_changes(layer, s100, s500, excluded, fold, names):
    """Per statement: how the layer's sets moved from the 100 Hz to the 500 Hz scores, and the mean score change."""
    ok = ~np.asarray(excluded, bool)
    sets100, sets500 = conformal.apply(layer, s100), conformal.apply(layer, s500)
    d = np.asarray(s500, np.float64) - np.asarray(s100, np.float64)
    fold = np.asarray(fold)
    codes = (conformal.EMPTY, conformal.YES, conformal.NO, conformal.BOTH)
    out = []
    for j, name in enumerate(names):
        changed = ok & (sets100[:, j] != sets500[:, j])
        moves = {f"{conformal.SET_NAMES[a]} -> {conformal.SET_NAMES[b]}":
                 int((changed & (sets100[:, j] == a) & (sets500[:, j] == b)).sum())
                 for a in codes for b in codes if a != b}
        row = {"statement": name, "changed": int(changed.sum()), "pairs": int(ok.sum()),
               "transitions": {k: v for k, v in moves.items() if v}}
        for tag, m in (("all", ok), ("fold9", ok & (fold == 9)), ("fold10", ok & (fold == 10))):
            row[f"mean_diff_{tag}"] = float(d[m, j].mean()) if m.any() else None
            row[f"mean_abs_diff_{tag}"] = float(np.abs(d[m, j]).mean()) if m.any() else None
        out.append(row)
    return out
