import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

N_SAMPLES = 1000
N_LEADS = 12
SAMPLE_RATE = 100


def read_record(release, filename):
    """One 100 Hz record as float64 (1000, 12) in mV, with its lead names."""
    import wfdb
    signal, fields = wfdb.rdsamp(str(release / filename))
    if signal.shape != (N_SAMPLES, N_LEADS) or fields["fs"] != SAMPLE_RATE:
        raise ValueError(f"{filename}: shape {signal.shape} at {fields['fs']} Hz")
    return signal, fields["sig_name"]


def build_cache(data_dir, cache_dir):
    """Pack every record into one array, with the labels and folds in the same row order."""
    release = data.find_release(data_dir)
    records, statements = data.load_metadata(data_dir)
    records = records.sort_index()
    kept_ids = data.keep_diagnostic(records, statements).index.to_numpy()
    ecg_id = records.index.to_numpy()

    # float32 holds the recordings' 0.001 mV steps; float16 does not at large amplitudes
    signals = np.empty((len(records), N_SAMPLES, N_LEADS), dtype=np.float32)
    lead_order = None
    for i, filename in enumerate(records.filename_lr):
        signal, leads = read_record(release, filename)
        if lead_order is None:
            lead_order = leads
        if leads != lead_order:
            raise ValueError(f"{filename}: lead order {leads}")
        signals[i] = signal
        if (i + 1) % 2000 == 0:
            print(f"read {i + 1} of {len(records)}", flush=True)

    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "signals.npy", signals)
    # records without a diagnostic statement stay in, with kept set to False
    np.savez(cache_dir / "meta.npz",
             ecg_id=ecg_id.astype(np.int32),
             strat_fold=records.strat_fold.to_numpy().astype(np.int8),
             patient_id=records.patient_id.to_numpy().astype(np.int64),
             kept=np.isin(ecg_id, kept_ids),
             labels=data.label_matrix(records, statements).to_numpy().astype(np.int8))
    info = {"label_order": list(statements), "lead_order": lead_order, "units": "mV",
            "sampling_rate_hz": SAMPLE_RATE, "shape": list(signals.shape), "dtype": "float32"}
    (cache_dir / "cache.json").write_text(json.dumps(info, indent=2))


def load_cache(cache_dir, with_signals=True):
    """The cache as a dict of row aligned arrays; signals are memory mapped."""
    cache_dir = Path(cache_dir).expanduser()
    info = json.loads((cache_dir / "cache.json").read_text())
    with np.load(cache_dir / "meta.npz") as meta:
        cache = {k: meta[k] for k in meta.files}
    cache["label_order"] = info["label_order"]
    cache["lead_order"] = info["lead_order"]
    if with_signals:
        cache["signals"] = np.load(cache_dir / "signals.npy", mmap_mode="r")
    return cache


def fold_rows(cache, folds):
    return np.flatnonzero(cache["kept"] & np.isin(cache["strat_fold"], list(folds)))


def save_scores(path, cache, rows, scores, **extra):
    """Save scores with their labels and ids, so later steps do not need the cache."""
    np.savez(path, scores=scores, labels=cache["labels"][rows], ecg_id=cache["ecg_id"][rows],
             patient_id=cache["patient_id"][rows], statements=np.array(cache["label_order"]), **extra)


def target_columns(cache):
    """Column indices and names of the 18 rare statements, chosen by the rule in data.py."""
    kept = cache["kept"]
    labels = pd.DataFrame(cache["labels"][kept], columns=cache["label_order"])
    names = [row[0] for row in data.select_targets(labels, cache["strat_fold"][kept])]
    return [cache["label_order"].index(name) for name in names], names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args()
    build_cache(args.data_dir, args.cache_dir)


if __name__ == "__main__":
    main()
