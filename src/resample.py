import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE_IN = 500
N_SAMPLES_IN = 5000
N_SAMPLES_OUT = 1000
N_LEADS = 12
DOWN = 5
FILTER_WINDOW = ("kaiser", 5.0)
# line padding avoids a step at the record ends when a lead has an offset or drift
PADDING = "line"
INVALID_SAMPLE = -32768
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# 16 bit samples, with an optional byte offset as in the Georgia .mat files
SAMPLE_FORMAT = re.compile(r"16(?:x1)?(?:\+(\d+))?")


def parse_header(text):
    """A WFDB header as a dict: record line, signal lines and the diagnosis codes."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    body = [line for line in lines if not line.startswith("#")]
    comments = [line[1:].strip() for line in lines if line.startswith("#")]
    if not body:
        raise ValueError("no record line")
    record = body[0].split()
    if len(record) < 4:
        raise ValueError(f"record line has {len(record)} fields")
    try:
        n_signals = int(record[1])
        sample_rate = float(re.split(r"[/(]", record[2])[0])
        n_samples = int(record[3])
    except ValueError as error:
        raise ValueError(f"record line not numeric: {body[0]!r}") from error
    if len(body) - 1 != n_signals:
        raise ValueError(f"{len(body) - 1} signal lines, header says {n_signals}")
    signals = []
    for line in body[1:]:
        fields = line.split()
        if len(fields) < 9:
            raise ValueError(f"signal line has {len(fields)} fields: {line!r}")
        # the third field is gain(baseline)/units, with baseline and units optional
        match = re.fullmatch(r"([^(/]+)(?:\(([^)]*)\))?(?:/(.+))?", fields[2])
        gain, baseline, units = match.groups() if match else (fields[2], None, None)
        signals.append({"file": fields[0], "format": fields[1], "gain": gain, "baseline": baseline,
                        "units": units, "adc_res": fields[3], "adc_zero": fields[4], "lead": " ".join(fields[8:])})
    keys = {}
    for comment in comments:
        if ":" in comment:
            key, value = comment.split(":", 1)
            keys[key.strip()] = value.strip()
    dx = [code.strip() for code in keys.get("Dx", "").split(",") if code.strip()]
    return {"n_signals": n_signals, "sample_rate": sample_rate, "n_samples": n_samples,
            "signals": signals, "dx": dx}


def signal_layout(header_path):
    """Where the samples are and how to scale them, checked from the header alone."""
    header_path = Path(header_path)
    name = header_path.name
    header = parse_header(header_path.read_text(encoding="utf-8"))
    if header["n_signals"] != N_LEADS or header["sample_rate"] != SAMPLE_RATE_IN:
        raise ValueError(f"{name}: {header['n_signals']} signals at {header['sample_rate']} Hz")
    signals = header["signals"]
    files = {s["file"] for s in signals}
    if len(files) != 1:
        raise ValueError(f"{name}: signal lines name {sorted(files)}")
    offsets = set()
    for s in signals:
        match = SAMPLE_FORMAT.fullmatch(s["format"])
        if not match:
            raise ValueError(f"{name}: format {s['format']}")
        offsets.add(int(match.group(1) or 0))
    if len(offsets) != 1:
        raise ValueError(f"{name}: byte offsets {sorted(offsets)}")
    leads = [s["lead"].upper() for s in signals]
    if leads != LEADS:
        raise ValueError(f"{name}: leads {leads}")
    gain, baseline = np.empty(N_LEADS), np.empty(N_LEADS)
    for i, s in enumerate(signals):
        if s["units"] != "mV":
            raise ValueError(f"{name}: lead {leads[i]} units {s['units']}")
        gain[i] = float(s["gain"])
        # WFDB uses adc_zero when no baseline is given
        baseline[i] = int(s["baseline"] if s["baseline"] is not None else s["adc_zero"])
        if not gain[i] > 0:
            raise ValueError(f"{name}: lead {leads[i]} gain {gain[i]}")
    signal_file = header_path.parent / files.pop()
    offset = offsets.pop()
    expected_size = offset + 2 * N_LEADS * header["n_samples"]
    if not signal_file.is_file() or signal_file.stat().st_size != expected_size:
        raise ValueError(f"{name}: {signal_file.name} missing or not {expected_size} bytes")
    return {"file": signal_file, "offset": offset, "gain": gain, "baseline": baseline,
            "n_samples": header["n_samples"]}


def read_record(header_path):
    """Digital samples (5000, 12) with each lead's gain and baseline."""
    layout = signal_layout(header_path)
    if layout["n_samples"] != N_SAMPLES_IN:
        raise ValueError(f"{Path(header_path).name}: {layout['n_samples']} samples")
    # little endian int16, leads interleaved
    raw = np.frombuffer(layout["file"].read_bytes(), dtype="<i2", offset=layout["offset"])
    return raw.reshape(N_SAMPLES_IN, N_LEADS), layout["gain"], layout["baseline"]


def quality(digital):
    invalid = (digital == INVALID_SAMPLE).sum(axis=0)
    flat = digital.min(axis=0) == digital.max(axis=0)
    return {"invalid_per_lead": invalid.astype(int).tolist(), "n_invalid": int(invalid.sum()),
            "flat_leads": [LEADS[i] for i in np.flatnonzero(flat)]}


def downsample(x):
    return resample_poly(x, up=1, down=DOWN, axis=0, window=FILTER_WINDOW, padtype=PADDING)


def convert(header_path, amplitude_factor=1.0):
    """A 500 Hz record as float32 (1000, 12) in mV, or None when it holds invalid samples."""
    digital, gain, baseline = read_record(header_path)
    q = quality(digital)
    if q["n_invalid"]:
        return None, q
    millivolts = (digital.astype(np.float64) - baseline) / gain
    # used only by the negative control of the conversion check
    if amplitude_factor != 1.0:
        millivolts = millivolts * amplitude_factor
    return downsample(millivolts).astype(np.float32), q
