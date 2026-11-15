import re
from collections import Counter
from pathlib import Path

import pandas as pd

from . import resample

REFERENCE = Path(__file__).resolve().parent.parent / "reference"
CANDIDATES = ("Georgia", "Chapman_Shaoxing", "CPSC")
MIN_POSITIVES = 9
# the Challenge counted PTB-XL 1.0.1 and this project uses 1.0.3, so counts may differ by a few records
COUNT_TOLERANCE = 3
PATIENT_KEY = re.compile(r"id|patient|subject|mrn", re.IGNORECASE)

# SCP statement to Challenge abbreviation, None where the Challenge has no counterpart
SCP_TO_CHALLENGE = {
    "LAO/LAE": "LAE", "RVH": "RVH", "LPFB": "LPFB", "RAO/RAE": "RAH",
    "LNGQT": "LQT", "ISCIN": "IIs", "ISCLA": "LIs", "AMI": "AnMI",
    "ILMI": None, "ALMI": None, "INJAS": None, "LMI": None, "DIG": None,
    "ISCIL": None, "ISCAS": None, "INJAL": None, "ANEUR": None, "EL": None,
}


def challenge_table(reference=REFERENCE):
    """The Challenge 2021 code table: SNOMED CT code and positives per dataset, by abbreviation."""
    table = pd.concat([pd.read_csv(Path(reference) / "dx_mapping_scored.csv"),
                       pd.read_csv(Path(reference) / "dx_mapping_unscored.csv")], ignore_index=True)
    table["Abbreviation"] = table.Abbreviation.str.strip()
    table["SNOMEDCTCode"] = table.SNOMEDCTCode.astype(str).str.strip()
    return table.set_index("Abbreviation")


def corroborate(targets, table):
    """Each target's PTB-XL count against the Challenge's own PTB-XL count for the mapped code."""
    rows = []
    for name, total in targets:
        abbr = SCP_TO_CHALLENGE[name]
        row = {"statement": name, "ours": total, "abbreviation": abbr, "theirs": None, "difference": None,
               "corroborated": False}
        if abbr is not None:
            theirs = int(table.loc[abbr, "PTB_XL"])
            row.update(theirs=theirs, difference=theirs - total, corroborated=abs(theirs - total) <= COUNT_TOLERANCE)
        rows.append(row)
    return pd.DataFrame(rows).astype({"theirs": "Int64", "difference": "Int64"})


def screen(corroborated, table):
    """Positives of each corroborated statement in each candidate dataset."""
    names = list(corroborated.loc[corroborated.corroborated, "statement"])
    counts = pd.DataFrame({c: [int(table.loc[SCP_TO_CHALLENGE[s], c]) for s in names] for c in CANDIDATES},
                          index=names)
    usable = {c: [s for s in names if counts.loc[s, c] >= MIN_POSITIVES] for c in CANDIDATES}
    return counts, usable


def prevalence_shift(totals, table, n_ptbxl, n_georgia, statements):
    """Prevalence of each statement in PTB-XL and in Georgia, and their ratio."""
    rows = []
    for name in statements:
        n_p, n_g = totals[name], int(table.loc[SCP_TO_CHALLENGE[name], "Georgia"])
        p_p, p_g = 100 * n_p / n_ptbxl, 100 * n_g / n_georgia
        rows.append({"statement": name, "ptbxl": n_p, "ptbxl_percent": p_p, "georgia": n_g,
                     "georgia_percent": p_g, "ratio": p_g / p_p if n_g else None})
    return pd.DataFrame(rows)


def georgia_header_facts(georgia_dir, table):
    """What the Georgia headers hold, read as text only, with label counts checked against the Challenge table."""
    root = Path(georgia_dir).expanduser()
    mapped = {s: a for s, a in SCP_TO_CHALLENGE.items() if a is not None}
    codes = {s: table.loc[a, "SNOMEDCTCode"] for s, a in mapped.items()}
    sample_rates, n_signals, n_samples, lengths, lead_orders, keys = (Counter() for _ in range(6))
    key_values = {}
    positives_all, positives_kept = Counter(), Counter()
    n_lead_mismatch = 0
    headers = sorted((root / "georgia").rglob("*.hea"))
    for path in headers:
        text = path.read_text(encoding="utf-8")
        header = resample.parse_header(text)
        sample_rates[header["sample_rate"]] += 1
        n_signals[header["n_signals"]] += 1
        n_samples[header["n_samples"]] += 1
        ten_seconds = 10 * header["sample_rate"]
        length = "short" if header["n_samples"] < ten_seconds else ("ten" if header["n_samples"] == ten_seconds else "long")
        lengths[length] += 1
        leads = tuple(s["lead"] for s in header["signals"])
        lead_orders[leads] += 1
        n_lead_mismatch += [x.upper() for x in leads] != resample.LEADS
        for line in text.splitlines():
            if line.startswith("#") and ":" in line:
                key, value = line[1:].split(":", 1)
                keys[key.strip()] += 1
                key_values.setdefault(key.strip(), set()).add(value.strip())
        for name, code in codes.items():
            if code in header["dx"]:
                positives_all[name] += 1
                positives_kept[name] += length != "short"
    positives = pd.DataFrame([{"statement": s, "code": codes[s], "all": positives_all[s], "kept": positives_kept[s],
                               "challenge_table": int(table.loc[mapped[s], "Georgia"]),
                               "matches_table": positives_all[s] == int(table.loc[mapped[s], "Georgia"]),
                               "kept_meets_floor": positives_kept[s] >= MIN_POSITIVES} for s in mapped])
    return {
        "records": len(headers),
        "sample_rates": dict(sample_rates), "n_signals": dict(n_signals), "n_samples": dict(sorted(n_samples.items())),
        "lengths": dict(lengths), "kept": len(headers) - lengths["short"],
        "lead_orders": lead_orders.most_common(), "records_with_other_lead_order": n_lead_mismatch,
        "comment_keys": {k: {"records": v, "distinct_values": len(key_values[k])} for k, v in keys.most_common()},
        "possible_patient_keys": sorted(k for k in keys if PATIENT_KEY.search(k)),
        "positives": positives,
    }
