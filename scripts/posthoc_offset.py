import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from scripts.conversion_check import record_path
from src import conformal, data, evaluate, georgia, model, posthoc, resample, signals

OFFSET_MS = 1.25
SHIFT_GRID = (0.0, 0.5, 0.75, 1.0, 1.1, 1.25, 1.4, 1.5, 1.75, 2.0, 2.5)
TRAINING_FOLDS = range(1, 9)
TRAINING_SAMPLE = 400
TRAINING_SHIFTS = (0.0, 1.0, 1.25, 1.5)
SAMPLE_SEED = 20261117
NOISE_SEED = 20261117
# half a microvolt either way, a re-rounding of the 100 Hz files
NOISE_MV = 0.0005
VARIANTS = {
    "converted": "the 500 Hz files through the conversion (what the check scored)",
    "advanced": "the 500 Hz files advanced by 1.25 ms, then converted",
    "advanced_rounded": "the same, rounded to 1 µV",
    "converted_rounded": "the 500 Hz files through the conversion, rounded to 1 µV",
    "delayed_100hz": "the 100 Hz files delayed by 1.25 ms, no conversion",
    "noise_100hz": "the 100 Hz files with uniform noise of 0.5 µV either way",
}


def medians(numerator, denominator, root=False):
    ratio = numerator / denominator
    return float(np.median(np.sqrt(ratio) if root else ratio))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--ptbxl", required=True, help="PTB-XL folder holding records500")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)
    release = data.find_release(args.ptbxl)
    cache = signals.load_cache(args.cache_dir)

    # fold 9 only: the calibration fold; fold 10 and Georgia are not read
    rows = signals.fold_rows(cache, [9])
    with np.load(results / "fold9_scores.npz") as z:
        ecg_id, saved100, labels, statements = z["ecg_id"], z["scores"], z["labels"], list(z["statements"])
    if not np.array_equal(cache["ecg_id"][rows], ecg_id):
        raise ValueError("the cache's fold 9 rows are not the scored records")
    # the 100 Hz files store whole microvolts
    reference_uv = np.round(np.asarray(cache["signals"][rows], dtype=np.float64) * 1000.0)
    reference_mv = reference_uv / 1000.0
    n = len(rows)

    stored = {k: np.empty((n, resample.N_SAMPLES_OUT, resample.N_LEADS), np.float32)
              for k in ("converted", "advanced", "advanced_rounded", "converted_rounded")}
    grid = np.zeros((len(SHIFT_GRID), 3))
    cross = 0.0
    sxy, sxx, syy = (np.zeros(resample.N_LEADS) for _ in range(3))
    power = {k: np.empty((n, len(posthoc.POWER_EDGES), resample.N_LEADS))
             for k in ("advanced", "reference", "residual", "residual_converted")}
    largest = np.zeros((n, resample.N_LEADS))
    sum_square = 0.0
    for i, e in enumerate(ecg_id):
        digital, gain, baseline = resample.read_record(record_path(release, int(e)))
        if resample.quality(digital)["n_invalid"]:
            raise ValueError(f"record {e} holds invalid samples")
        x500 = (digital.astype(np.float64) - baseline) / gain
        y = reference_mv[i]
        z = resample.downsample(x500)
        for g, ms in enumerate(SHIFT_GRID):
            moved = z if ms == 0 else resample.downsample(posthoc.shift(x500, ms, resample.SAMPLE_RATE_IN))
            grid[g] += posthoc.agreement(moved, reference_uv[i])
            if ms == OFFSET_MS:
                advanced = moved
        cross = cross + posthoc.spectrum(z) * np.conj(posthoc.spectrum(y))
        zc = z[posthoc.INTERIOR] - z[posthoc.INTERIOR].mean(axis=0)
        yc = y[posthoc.INTERIOR] - y[posthoc.INTERIOR].mean(axis=0)
        sxy, sxx, syy = sxy + (zc * yc).sum(0), sxx + (zc * zc).sum(0), syy + (yc * yc).sum(0)
        sum_square += float((yc * yc).sum())
        power["advanced"][i], power["reference"][i] = posthoc.band_power(advanced), posthoc.band_power(y)
        power["residual"][i] = posthoc.band_power(advanced - y)
        power["residual_converted"][i] = posthoc.band_power(z - y)
        largest[i] = np.abs(z - y)[posthoc.INTERIOR].max(axis=0) * 1000.0
        stored["converted"][i], stored["advanced"][i] = z, advanced
        stored["converted_rounded"][i] = np.round(z * 1000.0) / 1000.0
        stored["advanced_rounded"][i] = np.round(advanced * 1000.0) / 1000.0
        if (i + 1) % 500 == 0:
            print(f"read {i + 1} of {n}", flush=True)

    out = {"records": n}
    per_band, fitted = posthoc.lags_ms(cross)
    out["lag_ms"] = {"bands": [list(b) for b in posthoc.SPECTRUM_BANDS], "per_lead_band": per_band.tolist(),
                     "fitted": fitted.tolist(), "fitted_range": [float(fitted.min()), float(fitted.max())],
                     "fit_band": list(posthoc.LAG_FIT), "leads": resample.LEADS}
    total = n * resample.N_LEADS * (posthoc.INTERIOR.stop - posthoc.INTERIOR.start)
    out["shift_grid"] = [{"ms": ms, "within_1uv": w / total, "exact": x / total, "mean_abs_uv": a / total}
                         for ms, (w, x, a) in zip(SHIFT_GRID, grid)]
    out["best_shift_ms"] = SHIFT_GRID[int(np.argmax(grid[:, 0]))]
    out["correlation_per_lead"] = (sxy / np.sqrt(sxx * syy)).tolist()
    out["signal_rms_uv"] = float(np.sqrt(sum_square / total) * 1000.0)

    # band powers per record and lead; the figures are medians over record leads
    p, last = power, len(posthoc.POWER_EDGES) - 1
    bands = list(zip(posthoc.POWER_EDGES[:-1], posthoc.POWER_EDGES[1:]))
    as_converted = medians(p["residual_converted"][:, last], p["reference"][:, last])
    offset_removed = medians(p["residual"][:, last], p["reference"][:, last])
    out["power"] = {
        "residual_over_signal": {"as_converted": as_converted, "offset_removed": offset_removed},
        "share_removed": 1.0 - offset_removed / as_converted,
        "amplitude_ratio_by_band": [[lo, hi, medians(p["advanced"][:, b], p["reference"][:, b], root=True)]
                                    for b, (lo, hi) in enumerate(bands)],
        "residual_share_by_band": [[lo, hi, medians(p["residual"][:, b], p["residual"][:, last])]
                                   for b, (lo, hi) in enumerate(bands)],
        "residual_share_above_40hz": medians(p["residual"][:, 4] + p["residual"][:, 5], p["residual"][:, last]),
    }

    # the record with the largest single difference
    i, lead = np.unravel_index(int(np.argmax(largest)), largest.shape)
    digital, gain, baseline = resample.read_record(record_path(release, int(ecg_id[i])))
    z = resample.downsample((digital.astype(np.float64) - baseline) / gain)
    gap = np.abs(z[:, lead] - reference_mv[i][:, lead]) * 1000.0
    over = np.flatnonzero(gap > 1000)
    out["largest_difference"] = {
        "ecg_id": int(ecg_id[i]), "lead": resample.LEADS[lead], "uv": float(largest[i, lead]),
        "samples_over_1mv": int(len(over)), "first_and_last": [int(over.min()), int(over.max())] if len(over) else None,
        "range_500hz_uv": [int(digital[:, lead].min()), int(digital[:, lead].max())],
        "range_100hz_uv": [int(reference_uv[i][:, lead].min()), int(reference_uv[i][:, lead].max())]}

    # the same lag and agreement on a sample of the training folds
    train = np.sort(cache["ecg_id"][np.isin(cache["strat_fold"], list(TRAINING_FOLDS))])
    sample = np.random.default_rng(SAMPLE_SEED).choice(train, TRAINING_SAMPLE, replace=False)
    where = {int(e): r for r, e in enumerate(cache["ecg_id"])}
    cross_t, counts, used = 0.0, np.zeros(len(TRAINING_SHIFTS)), 0
    for e in sample:
        digital, gain, baseline = resample.read_record(record_path(release, int(e)))
        if resample.quality(digital)["n_invalid"]:
            continue
        x500 = (digital.astype(np.float64) - baseline) / gain
        y_uv = np.round(np.asarray(cache["signals"][where[int(e)]], dtype=np.float64) * 1000.0)
        z = resample.downsample(x500)
        cross_t = cross_t + posthoc.spectrum(z) * np.conj(posthoc.spectrum(y_uv / 1000.0))
        for g, ms in enumerate(TRAINING_SHIFTS):
            moved = z if ms == 0 else resample.downsample(posthoc.shift(x500, ms, resample.SAMPLE_RATE_IN))
            counts[g] += posthoc.agreement(moved, y_uv)[0]
        used += 1
    _, fitted_t = posthoc.lags_ms(cross_t)
    per_sample = resample.N_LEADS * (posthoc.INTERIOR.stop - posthoc.INTERIOR.start)
    out["training_sample"] = {"seed": SAMPLE_SEED, "drawn": TRAINING_SAMPLE, "used": used, "fitted_lag_ms": fitted_t.tolist(),
                              "within_1uv": [[ms, c / (used * per_sample)] for ms, c in zip(TRAINING_SHIFTS, counts)]}

    # the frozen model on the laptop's CPU; each variant is compared with the 100 Hz files scored the same way
    device = torch.device("cpu")
    net, mean, sd = model.load_model(results / "model.pt", device)

    def score(x):
        return model.predict(net, model.standardise(x, np.arange(len(x)), mean, sd, device))

    noise = np.random.default_rng(NOISE_SEED).uniform(-NOISE_MV, NOISE_MV, size=reference_mv.shape)
    stored["delayed_100hz"] = np.stack([posthoc.shift(v, -OFFSET_MS, signals.SAMPLE_RATE) for v in reference_mv]).astype(np.float32)
    stored["noise_100hz"] = (reference_mv + noise).astype(np.float32)
    del noise
    scores = {"100hz": score(reference_mv.astype(np.float32))}
    for name in VARIANTS:
        scores[name] = score(stored.pop(name))
        print(f"scored {name}", flush=True)

    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    columns = [statements.index(s) for s in names]
    y = labels[:, columns].astype(bool)
    with np.load(results / "scores500.npz") as z:
        position = {int(e): r for r, e in enumerate(z["ecg_id"])}
        picked = [position[int(e)] for e in ecg_id]
        saved500, excluded = z["scores"][picked], z["excluded"][picked]
    saved = saved100[:, columns].astype(np.float64)
    # as in the check: calibration pairs lying exactly on a threshold are set aside
    on_threshold = (y & ((1.0 - saved) == layer.q_pos)) | (~y & (saved == layer.q_neg))
    keep = ~on_threshold & ~excluded[:, None]
    kept = keep.sum(axis=0)
    reference = scores["100hz"][:, columns].astype(np.float64)
    mapped = [names.index(s) for s in georgia.STATEMENTS]

    def over(changed):
        return [names[j] for j in range(len(names)) if not int(changed[j]) <= evaluate.CHANGED_SETS_LIMIT * int(kept[j])]

    check = posthoc.sets_changed(layer, saved, saved500[:, columns].astype(np.float64), keep)
    witness = posthoc.sets_changed(layer, saved, reference, keep)
    out["model"] = {
        "device": "cpu", "kept_pairs": kept.tolist(), "on_threshold": int(on_threshold.sum()),
        "allowed_per_statement": [int(Fraction(int(k)) * evaluate.CHANGED_SETS_LIMIT) for k in kept],
        "laptop_against_saved": {"largest_score_difference": float(np.abs(scores["100hz"] - saved100).max()),
                                 "sets_changed": int(witness.sum())},
        "check_from_saved_scores": {"changed": int(check.sum()), "over": over(check)},
        "variants": {}}
    for name, label in VARIANTS.items():
        variant = scores[name][:, columns].astype(np.float64)
        changed = posthoc.sets_changed(layer, reference, variant, keep)
        out["model"]["variants"][name] = {
            "label": label, "changed": int(changed.sum()), "share": float(changed.sum() / kept.sum()),
            "per_statement": changed.tolist(), "over": over(changed),
            "mapped_coverage_change": posthoc.coverage_change(layer, reference, variant, y, keep, mapped)}
    b, a = out["model"]["variants"]["converted"]["changed"], out["model"]["variants"]["advanced"]["changed"]
    out["model"]["removed_by_offset"] = {"sets": b - a, "of": b, "share": (b - a) / b}
    out["statements"] = names
    (results / "posthoc_offset.json").write_text(json.dumps(out, indent=1))

    print(f"{n} fold 9 records")
    print("lag from the cross spectrum, ms, per lead and band " + str(out["lag_ms"]["bands"]))
    for lead, row, f in zip(resample.LEADS, per_band, fitted):
        print(f"  {lead:4s} " + " ".join(f"{v:.3f}" for v in row) + f"   fitted {f:.3f}")
    print(f"fitted over {posthoc.LAG_FIT} Hz: {fitted.min():.3f} to {fitted.max():.3f} ms; "
          f"training sample ({used} records): {min(fitted_t):.3f} to {max(fitted_t):.3f} ms")
    for r in out["shift_grid"]:
        print(f"advanced by {r['ms']:.2f} ms: within 1 µV {r['within_1uv']:.3%}, exactly equal {r['exact']:.3%}, "
              f"mean absolute difference {r['mean_abs_uv']:.3f} µV")
    print(f"best shift {out['best_shift_ms']} ms; training sample within 1 µV "
          + ", ".join(f"{ms} ms {v:.3%}" for ms, v in out["training_sample"]["within_1uv"]))
    pw = out["power"]
    print(f"residual power over the signal's, median: as converted {pw['residual_over_signal']['as_converted']:.2e}, "
          f"offset removed {pw['residual_over_signal']['offset_removed']:.2e}; share removed {pw['share_removed']:.3f}")
    print("amplitude ratio by band: " + "; ".join(f"{lo} to {hi:.0f} Hz {v:.3f}" for lo, hi, v in pw["amplitude_ratio_by_band"]))
    print("residual share by band: " + "; ".join(f"{lo} to {hi:.0f} Hz {v:.3f}" for lo, hi, v in pw["residual_share_by_band"])
          + f"; above 40 Hz {pw['residual_share_above_40hz']:.3f}")
    print(f"correlation per lead: {np.round(out['correlation_per_lead'], 4).tolist()}; signal rms {out['signal_rms_uv']:.1f} µV")
    d = out["largest_difference"]
    print(f"largest difference: ecg_id {d['ecg_id']} lead {d['lead']} {d['uv']:.0f} µV; {d['samples_over_1mv']} samples over 1 mV "
          f"({d['first_and_last']}); 500 Hz range {d['range_500hz_uv']}, 100 Hz range {d['range_100hz_uv']}")
    m = out["model"]
    print(f"laptop against the saved fold 9 scores: largest difference {m['laptop_against_saved']['largest_score_difference']:.2e}, "
          f"sets changed among kept pairs {m['laptop_against_saved']['sets_changed']}")
    print(f"the check on fold 9 from the saved scores: {m['check_from_saved_scores']['changed']} changed, "
          f"{len(m['check_from_saved_scores']['over'])} statements over 1%")
    for name, v in m["variants"].items():
        print(f"{v['label']:66s} {v['changed']:4d} {v['share']:.2%}  over 1%: {len(v['over'])} {v['over']}  "
              f"mapped coverage change {v['mapped_coverage_change']:+.5f}")
    r = m["removed_by_offset"]
    print(f"removing the offset removes {r['sets']} of {r['of']} changed sets ({r['share']:.0%})")


if __name__ == "__main__":
    main()
