import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import beta as beta_dist
from scipy.stats import betabinom

from src import conformal, data, resample, signals

# greens, indigo and charcoal, with gold for a mark that was missed; every series also has its own marker
INK, INK2, MUTED = "#0b0b0b", "#4a5250", "#8a9592"
GRID, AXIS, RECESSIVE = "#e3e8e6", "#c9d1ce", "#c9d1ce"
GREEN, INDIGO, CHARCOAL, GOLD = "#13866f", "#5b6fc2", "#3f4a48", "#c99700"
RULE_STYLE = {"layer": (GREEN, "o", "Conformal layer"),
              "probability": (INDIGO, "D", "Probability rule"),
              "marginal": (CHARCOAL, "s", "Marginal rule")}
ARM_NAMES = {"unweighted": "Untreated", "class_weights": "Class weights", "focal": "Focal loss",
             "oversampling": "Oversampling"}
# short forms of PTB-XL's descriptions (scp_statements.csv) of the 18 rare statements
STATEMENT_NAMES = {"ILMI": "inferolateral infarction", "LAO/LAE": "left atrial overload",
                   "AMI": "anterior infarction", "ALMI": "anterolateral infarction",
                   "ISCIN": "ischaemic, inferior leads", "INJAS": "injury, anteroseptal leads",
                   "LMI": "lateral infarction", "DIG": "digitalis effect",
                   "ISCIL": "ischaemic, inferolateral leads", "LPFB": "left posterior fascicular block",
                   "ISCAS": "ischaemic, anteroseptal leads", "INJAL": "injury, anterolateral leads",
                   "ISCLA": "ischaemic, lateral leads", "RVH": "right ventricular hypertrophy",
                   "LNGQT": "long QT interval", "ANEUR": "ventricular aneurysm pattern",
                   "RAO/RAE": "right atrial overload", "EL": "electrolytes or drug"}
# inches; 6.5 is the report's text width on A4 with 2 cm margins
SINGLE, FULL = 4.6, 6.5
NO_DATE = {"pdf": {"CreationDate": None, "ModDate": None}, "png": {}}
CAPTIONS = {}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, out, name, caption, tight=True):
    if tight:
        fig.tight_layout()
    extra = {} if tight else {"pad_inches": 0.03}
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", metadata=NO_DATE[ext], **extra)
    plt.close(fig)
    CAPTIONS[name] = caption
    print(f"saved {name}")


def with_minus(v, decimals=4):
    return f"{v:.{decimals}f}".replace("-", "−")


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    low = 0.0 if k == 0 else float(beta_dist.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1 - a, k + 1, n - k))
    return low, high


def load(results, name):
    return json.loads((results / name).read_text(encoding="utf-8"))


def fold9(results):
    layer = conformal.load_thresholds(results / "layer.npz")
    names = list(layer.statements)
    with np.load(results / "fold9_scores.npz") as z:
        columns = [list(z["statements"]).index(n) for n in names]
        return names, z["scores"][:, columns], z["labels"][:, columns].astype(bool), z["ecg_id"], layer


# the data and the development folds

def fig1_counts(cache, out):
    kept = cache["kept"]
    counts = cache["labels"][kept].sum(axis=0).astype(int)
    names = list(cache["label_order"])
    targets = set(signals.target_columns(cache)[1])
    order = np.argsort(-counts, kind="stable")
    fig, ax = plt.subplots(figsize=(FULL, 3.4))
    x = np.arange(len(order))
    ax.bar(x, counts[order], width=0.8, color=[GREEN if names[i] in targets else RECESSIVE for i in order],
           edgecolor="white", linewidth=0.6)
    ax.set_yscale("log")
    ax.axhline(data.MAX_RECORDS, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(len(order) - 0.5, data.MAX_RECORDS * 1.12, "500-record ceiling", ha="right", va="bottom", color=INK2)
    ax.set_xticks(x, [names[i] for i in order], rotation=90)
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylabel("Records (log scale)")
    ax.grid(axis="x", visible=False)
    ax.bar([0], [0], color=GREEN, label="The 18 rare targets")
    ax.bar([0], [0], color=RECESSIVE, label="Other diagnostic statements")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92))
    ratio = counts.max() / counts.min()
    save(fig, out, "fig1_counts",
         f"Records per diagnostic statement among the {int(kept.sum()):,} kept PTB-XL records, "
         f"on a log scale. The commonest statement has {ratio:.1f} times as many records as the "
         "rarest. The 18 targets are the statements with at most 500 records and at least nine "
         "positives in both fold 9 and fold 10.")


def fig2_coverage(fold10, out):
    n = np.arange(9, 51)
    expected = np.array([conformal.conformal_rank(int(k), 0.10) / (k + 1) for k in n])
    fifth = np.array([data.fifth_percentile(int(k)) for k in n])
    fold9_counts = sorted({r["positives_fold9"] for r in fold10["statements"]})
    fig, ax = plt.subplots(figsize=(SINGLE, 3.0))
    ax.axhline(0.90, color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(50, 0.897, "90% target", ha="right", va="top", color=INK2)
    ax.plot(n, expected, color=GREEN, linewidth=2, label="Expected coverage, rank/(n + 1)")
    ax.plot(n, fifth, color=INDIGO, linewidth=2, label="5th percentile (Table A.1)")
    for k in fold9_counts:
        ax.plot([k, k], [0.70, 0.715], color=INK2, linewidth=1)
    ax.text(21.6, 0.718, "fold 9 counts", color=INK2, va="bottom")
    ax.set_xlim(8.5, 50.5)
    ax.set_ylim(0.70, 0.97)
    ax.set_xlabel("Calibration positives, n")
    ax.set_ylabel("Positive-class coverage")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    save(fig, out, "fig2_coverage",
         "Expected positive-class coverage and its 5th percentile against the number of "
         "calibration positives n, at alpha 0.10. Both jump each time floor((n + 1) alpha) steps "
         "up, which is why Table A.1's percentile column is not monotonic. For n from 9 to 18 the "
         "threshold is the lowest-scored positive. Ticks mark the fold 9 counts of the 18 targets.")


def fig3_arms(arm_results, out):
    pooled = {a: v["macro_pr_auc"] for a, v in arm_results["ranking"]["pooled"].items()}
    # per split values to four decimals, as reported
    splits = {a: [round(v[f"S{s}"], 4) for s in range(1, 5)] for a, v in arm_results["ranking"]["per_split_outer"].items()}
    arms = sorted(ARM_NAMES, key=lambda a: pooled[a])
    fig, ax = plt.subplots(figsize=(FULL, 1.55))
    for i, arm in enumerate(arms):
        ax.scatter(splits[arm], [i] * 4, s=22, facecolor="white", edgecolor=INK2, linewidth=1,
                   zorder=3, label="Each of the four splits" if i == 0 else None)
        ax.plot([np.mean(splits[arm])] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=1.4, zorder=2,
                label="Mean of the splits" if i == 0 else None)
        ax.scatter([pooled[arm]], [i], s=40, color=GREEN, zorder=4, label="The four splits pooled" if i == 0 else None)
        ax.text(pooled[arm] - 0.0012, i, f"{pooled[arm]:.4f}", ha="right", va="center", color=INK)
    ax.set_yticks(range(len(arms)), [ARM_NAMES[a] for a in arms])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.set_xlim(0.228, 0.316)
    ax.set_xlabel("Macro PR-AUC over the 18 rare diagnoses, out-of-fold scores of folds 1 to 8")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3)
    spread = max(pooled.values()) - min(pooled.values())
    means = [np.mean(splits[a]) for a in arms]
    save(fig, out, "fig3_arms",
         f"The four arms' macro PR-AUC over the 18 targets. Their per-split means lie within about "
         f"{max(means) - min(means):.3f} of each other, while the pooled values spread by "
         f"{spread:.3f}. Pooling across splits separates arms that are level split by split.")


def fig4_seeds(seeds_file, arm_results, out):
    seeds = {a: {f["seed"]: f["outer_pr_auc"] for f in fits} for a, fits in seeds_file["fits"].items()}
    gap = round(arm_results["seed_spread"]["gaps"]["pooled"], 4)
    arms = ["oversampling", "unweighted"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    for i, arm in enumerate(arms):
        vals = [seeds[arm][k] for k in range(1, 6)]
        ax.plot([min(vals), max(vals)], [i, i], color=RECESSIVE, linewidth=4, solid_capstyle="round", zorder=2)
        ax.scatter(vals, [i] * 5, s=22, color=GREEN, zorder=3, label="Training seeds 1-5" if i == 0 else None)
        ax.scatter([seeds[arm][0]], [i], s=28, marker="D", facecolor="white", edgecolor=INK2,
                   linewidth=1, zorder=3, label="Seed 0, the ladder fit" if i == 0 else None)
        ax.text(max(vals + [seeds[arm][0]]) + 0.0012, i, f"range {max(vals) - min(vals):.4f}", va="center", color=INK2)
    ax.set_yticks(range(2), [ARM_NAMES[a] for a in arms])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(None, ax.get_xlim()[1] + 0.006)
    ax.set_xlabel("Macro PR-AUC on split S1's outer pair")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    widest = max(max(v[k] for k in range(1, 6)) - min(v[k] for k in range(1, 6)) for v in seeds.values())
    save(fig, out, "fig4_seeds",
         f"Changing only the training seed moved S1 macro PR-AUC by up to {widest:.4f}. The pooled "
         f"gap between the two leading arms was {gap:+.4f}, inside that spread, so no treatment "
         "separated from training noise. Each seed-0 ladder value sits above its seed mean, the "
         "best-of-20 optimism.")


def fig5_search(trials, selected, out):
    x = np.arange(20)
    # six decimals, as the trial values are reported
    vals = np.array([round(t["best_metric"], 6) for t in trials])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    ax.bar(x, vals, width=0.75, color=[GREEN if k == selected else RECESSIVE for k in x], edgecolor="white", linewidth=0.6)
    ax.axhline(np.median(vals), color=INK2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(19.8, np.median(vals), f" median\n {np.median(vals):.3f}", ha="left", va="center", color=INK2, clip_on=False)
    ax.text(selected, vals[selected] + 0.003, f"trial {selected}\n{vals[selected]:.4f}", ha="center", va="bottom", color=INK)
    ax.set_ylim(0.25, 0.41)
    ax.set_xticks(x, [str(k) for k in x])
    ax.set_xlabel("Trial")
    ax.set_ylabel("Fold 8 macro PR-AUC")
    ax.grid(axis="x", visible=False)
    runner = np.sort(vals)[-2]
    save(fig, out, "fig5_search",
         f"The final search: best-epoch fold 8 macro PR-AUC for the 20 trials of the unweighted "
         f"arm. Trial {selected} was selected at {vals[selected]:.4f}, {vals[selected] - runner:.4f} "
         "above the runner-up. This is a best-of-20 selection value, not an estimate of performance.")


def fig6_abstention(results, out):
    names, s9, _, _, layer = fold9(results)
    rate = conformal.flagged(conformal.apply(layer, s9)).mean(axis=0)
    highlight = {"LPFB", "ISCAS"}
    fig, ax = plt.subplots(figsize=(FULL, 4.6))
    y = np.arange(len(names))
    ax.barh(y, rate, height=0.7, color=[INDIGO if n in highlight else GREEN for n in names], edgecolor="white", linewidth=0.6)
    for i, r in enumerate(rate):
        ax.text(r + 0.01, i, f"{r:.2f}", va="center", color=INK2)
    ax.set_yticks(y, [f"{n} ({int(k)})" for n, k in zip(names, layer.n_pos)])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of fold 9 records flagged")
    ax.set_ylabel("Statement (fold 9 positives)")
    ax.grid(axis="y", visible=False)
    ax.barh([0], [0], color=GREEN, label="Other statements")
    ax.barh([0], [0], color=INDIGO, label="Lowest positive scored near 2e-6")
    ax.legend(loc="lower right")
    save(fig, out, "fig6_abstention",
         f"Abstention of the frozen layer per statement on fold 9 (2,146 records), mean "
         f"{rate.mean():.3f}. In-sample on the calibration set: it estimates no coverage and judges "
         "no hypothesis. LPFB and ISCAS each hold one positive scored near zero, which sets their "
         "positive threshold.")


def fig7_scores(results, out):
    names, s9, y9, _, layer = fold9(results)
    fig, ax = plt.subplots(figsize=(FULL, 4.8))
    # vertical jitter
    rng = np.random.default_rng(20261104)
    for j, name in enumerate(names):
        pos = np.sort(s9[y9[:, j], j])
        jitter = rng.uniform(-0.18, 0.18, len(pos))
        ax.scatter(pos[1:], j + jitter[1:], s=9, color=GREEN, alpha=0.8, linewidth=0, zorder=3)
        ax.scatter(pos[:1], [j], s=22, color=INDIGO, zorder=4, linewidth=0)
        t = 1.0 - layer.q_pos[j]
        ax.plot([t, t], [j - 0.35, j + 0.35], color=INK, linewidth=1.2, zorder=5)
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Raw score of each fold 9 positive (log scale)")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=9, color=GREEN, label="Fold 9 positive")
    ax.scatter([], [], s=22, color=INDIGO, label="Lowest-scored positive")
    ax.plot([], [], color=INK, linewidth=1.2, label="Positive threshold: \"yes\" at or above")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, out, "fig7_scores",
         "Raw scores of the fold 9 positives per statement, with the frozen positive threshold. "
         "For 11 of the 18 statements the threshold is the lowest-scored positive, so one record "
         "decides it. LPFB's and ISCAS's lowest positives score near 2e-6. In-sample on the "
         "calibration set.")


# fold 10

def fig8_fold10_coverage(ev, out):
    rows = ev["statements"]
    n = len(rows)
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(FULL, 3.75), sharey=True,
                                  gridspec_kw={"width_ratios": [2.9, 1.0], "wspace": 0.06})
    fig.subplots_adjust(left=0.375, right=0.975)
    y = np.arange(n)
    # the layer is a ring and the probability rule a small diamond on the same line, so a diamond inside a ring
    # reads as equal coverage; the marginal rule sits just below
    dodge = {"layer": 0.0, "probability": 0.0, "marginal": 0.28}
    marker = {"layer": dict(s=46, facecolor="white", linewidth=1.3),
              "probability": dict(s=13, edgecolor="none"),
              "marginal": dict(s=18, edgecolor="none")}
    for j, r in enumerate(rows):
        ax.plot([r["fifth_percentile"]] * 2, [j - 0.4, j + 0.4], color=INK, linewidth=1.6,
                solid_capstyle="butt", zorder=3)
    for rule, z in (("layer", 4), ("probability", 5), ("marginal", 4)):
        c, mk, lab = RULE_STYLE[rule]
        v = np.array([r[f"{rule}.coverage"][0] for r in rows])
        kw = dict(marker[rule], edgecolor=c) if rule == "layer" else dict(marker[rule], color=c)
        ax.scatter(v, y + dodge[rule], marker=mk, zorder=z, label=lab, **kw)
    # the macro row, with its bootstrap interval
    ym = n + 1.1
    for rule, off in (("layer", -0.32), ("probability", 0.0), ("marginal", 0.32)):
        c, mk, _ = RULE_STYLE[rule]
        v, lo, hi = ev["macro"][f"{rule}.coverage.macro"]
        ax.plot([lo, hi], [ym + off] * 2, color=c, linewidth=1.8, solid_capstyle="round")
        ax.scatter([v], [ym + off], s=22, marker=mk, color=c, edgecolor="white", linewidth=0.5, zorder=4)
    for a in (ax, axb):
        a.axhline(n + 0.15, color=AXIS, linewidth=0.8)
        a.grid(axis="y", visible=False)
    ax.axvline(0.90, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.895, -0.75, "target 0.90", color=INK2, ha="right", va="bottom")
    ax.plot([0.80, 0.80], [n + 0.3, n + 1.9], color=INK2, linewidth=0.9, linestyle=(0, (1, 2)))
    ax.text(0.79, ym - 0.32, "0.80 bound", color=INK2, ha="right", va="center")
    ax.set_yticks(list(y) + [ym], [f"{r['statement']}  {STATEMENT_NAMES[r['statement']]} ({r['positives_fold9']})"
                                   for r in rows] + ["All 18 (macro, 95% interval)"])
    ax.set_ylim(n + 1.9, -0.9)
    ax.set_xlim(0.40, 1.02)
    ax.set_xlabel("(a) Coverage of the test positives\n(covered unless the set is {no})")
    # (b) the layer's share of records flagged for each diagnosis
    flagged = np.array([r["layer.abstention"][0] for r in rows])
    axb.barh(y, flagged, height=0.55, color=GREEN, alpha=0.75, zorder=3)
    v, lo, hi = ev["macro"]["layer.abstention.macro"]
    axb.plot([lo, hi], [ym, ym], color=GREEN, linewidth=1.8, solid_capstyle="round")
    axb.scatter([v], [ym], s=24, marker="o", color=GREEN, edgecolor="white", linewidth=0.5, zorder=4)
    axb.set_xlim(0, 1.0)
    axb.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    axb.set_xlabel("(b) Records flagged\nby the layer")
    axb.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=INK, linewidth=1.6, label="Floor (5th percentile)"),
               Line2D([], [], color=GREEN, marker="o", linestyle="none", markersize=6.5,
                      markerfacecolor="white", markeredgewidth=1.3, label=RULE_STYLE["layer"][2])]
    for rule in ("probability", "marginal"):
        c, mk, lab = RULE_STYLE[rule]
        handles.append(Line2D([], [], color=c, marker=mk, linestyle="none", markersize=4.5,
                              markeredgecolor="none", label=lab))
    axb.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.035), ncol=4,
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    below80 = [r["statement"] for r in rows if r["marginal.coverage"][0] < 0.80]
    miss = [r["statement"] for r in rows if r["layer.coverage_yes"][0] < r["fifth_percentile"]]
    mac = ev["macro"]
    diff = [(r["statement"], r["layer.coverage"][0], r["probability.coverage"][0]) for r in rows
            if r["layer.coverage"][0] != r["probability.coverage"][0]]
    where = "; ".join(f"{s} {a:.4f} against {b:.4f}" for s, a, b in diff)
    lowest = min(rows, key=lambda r: r["marginal.coverage"][0])
    sent = {rule: 100 * mac[f"{rule}.abstention.macro"][0] for rule in ("layer", "probability", "marginal")}
    marginal30 = next(p for p in ev["curves"]["marginal"] if p["alpha"] == 0.30)
    save(fig, out, "fig8_fold10_coverage",
         "(a) Fold 10 coverage of the rare positives for each statement (fold 9 positives in brackets) under "
         "the conformal layer, the probability rule and the marginal rule; (b) the share of fold 10 records "
         "the layer flagged for each statement. Read the green rings against the black ticks: each tick is "
         "that statement's Beta 5th percentile, its floor, and "
         f"no statement fell below its own ({len(miss)} misses; four were allowed). The marginal rule's "
         f"charcoal squares fall below 0.80 on {len(below80)} statements, from "
         f"{lowest['marginal.coverage'][0]:.4f} ({lowest['statement']}), "
         f"but its macro, {mac['marginal.coverage.macro'][0]:.4f}, has a 95% interval reaching "
         f"{mac['marginal.coverage.macro'][2]:.4f}, so H1's rule (the whole interval below 0.80) was not met. "
         f"The marginal rule here sends {sent['marginal']:.1f}% of statement-record pairs to review, the layer "
         f"{sent['layer']:.1f}% and the probability rule {sent['probability']:.1f}%. Set to send about as many "
         f"(α = 0.30, {100 * marginal30['abstention_macro']:.1f}%), the marginal rule covers "
         f"{marginal30['coverage_macro']:.4f} (Figure 10; a reading made after the results). "
         f"The probability rule's diamonds coincide with the layer's rings on {n - len(diff)} statements and fall "
         f"below them on {len(diff)} ({where}); those {len(diff)} account for the whole macro difference, "
         f"{mac['layer.coverage.macro'][0]:.4f} against {mac['probability.coverage.macro'][0]:.4f}. "
         "A positive counts as covered unless its set is {no}; for the layer this equals \"yes\" in "
         "the set on every statement. Intervals are from 1,000 patient resamples.", tight=False)


def fig9_abstention_prauc(ev, out):
    rows = ev["statements"]
    names = [r["statement"] for r in rows]
    # four decimals, as in the report's per statement table
    x = np.array([round(r["model.pr_auc"][0], 4) for r in rows])
    y = np.array([round(r["layer.abstention"][0], 4) for r in rows])
    rho, p_t = round(ev["H2"]["spearman"]["rho"], 4), round(ev["H2"]["spearman"]["p_t"], 4)
    lo, hi = (round(v, 4) for v in ev["H2"]["rho_interval"])
    fig, ax = plt.subplots(figsize=(FULL, 3.9))
    ax.scatter(x, y, s=36, color=GREEN, edgecolor="white", linewidth=0.7, zorder=3)
    left = {"LMI": (-5, -1), "INJAL": (-5, -6), "ALMI": (-5, -2), "ANEUR": (-5, 0), "EL": (-5, 3)}
    other = {"DIG": (5, -5), "RVH": (5, -4), "ISCIN": (5, -2), "ISCIL": (5, 2), "ILMI": (5, 3)}
    for s, xi, yi in zip(names, x, y):
        if s in left:
            (dx, dy), ha = left[s], "right"
        else:
            (dx, dy), ha = other.get(s, (5, 0)), "left"
        ax.annotate(s, (xi, yi), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", color=INK2)
    ax.set_xlim(0.0, 0.7)
    ax.set_ylim(0.0, 0.95)
    ax.set_xlabel("PR-AUC on fold 10")
    ax.set_ylabel("Layer abstention on fold 10")
    ax.text(0.97, 0.66,
            f"Spearman ρ = {with_minus(rho)}\n95% interval [{with_minus(lo)}, {with_minus(hi)}]\n"
            f"one-sided p = {p_t:.4f} (t approximation)\nH2's ρ clause needed p < 0.05",
            transform=ax.transAxes, ha="right", va="top", color=INK, linespacing=1.35)
    top2 = sorted(names, key=lambda s: -y[names.index(s)])[:2]
    save(fig, out, "fig9_abstention_prauc",
         "The layer's abstention on fold 10 against the model's PR-AUC on fold 10, one point per statement. "
         "Look for the downward tendency, and for how loose it is: statements the model ranks less well "
         f"tend to be flagged more often, with Spearman's ρ = {with_minus(rho)} (95% interval "
         f"{with_minus(lo)} to {with_minus(hi)}; one-sided p = {p_t:.4f}). That passed H2's ρ clause, one step of "
         f"the statistic above its pass mark. {top2[1]} and {top2[0]} sit far above the rest: each has one "
         "calibration positive scored near zero, which sets its threshold. The interval is from 1,000 "
         "patient resamples.", tight=False)


def fig10_risk_coverage(ev, post, out):
    curves = ev["curves"]
    mac = ev["macro"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.1))
    frozen = {"layer": lambda p: p["alpha_pos"] == 0.10 and p["alpha_neg"] == 0.01,
              "marginal": lambda p: p["alpha"] == 0.10, "band": lambda p: False}
    style = {"layer": RULE_STYLE["layer"], "band": RULE_STYLE["probability"], "marginal": RULE_STYLE["marginal"]}
    workload = 1 - mac["layer.abstention.macro"][0]
    # H3's comparator flags each statement at the layer's rate, so it is not a point of the band's grid
    comparator = {"x": 1 - mac["probability.abstention.macro"][0],
                  "selective_risk_macro": mac["probability.selective_risk.macro"][0],
                  "coverage_macro": mac["probability.coverage.macro"][0]}
    marginal30 = next(p for p in curves["marginal"] if p["alpha"] == 0.30)

    def draw(ax, key):
        ax.axvline(workload, color=INK2, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
        c, mk, _ = RULE_STYLE["probability"]
        ax.scatter([comparator["x"]], [comparator[key]], s=26, marker=mk, zorder=3, linewidth=1.0, facecolor=c, edgecolor=c)
        ax.scatter([comparator["x"]], [comparator[key]], s=120, marker="o", facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)
        for rule in ("layer", "band", "marginal"):
            c, mk, _ = style[rule]
            points = sorted(curves[rule], key=lambda p: 1 - p["abstention_macro"])
            xs = [1 - p["abstention_macro"] for p in points]
            ys = [p[key] for p in points]
            ax.plot(xs, ys, color=c, linewidth=1.6, zorder=2)
            for p, xi, yi in zip(points, xs, ys):
                uncalibrated = bool(p.get("uncalibrated_pos") or p.get("uncalibrated"))
                ax.scatter([xi], [yi], s=26, marker=mk, zorder=3, linewidth=1.0,
                           facecolor="white" if uncalibrated else c, edgecolor=c)
                if frozen[rule](p):
                    ax.scatter([xi], [yi], s=120, marker="o", facecolor="none", edgecolor=INK, linewidth=1.0, zorder=4)

    def name_marginal30(ax, key, offset, ha, va):
        ax.annotate("α = 0.30", (1 - marginal30["abstention_macro"], marginal30[key]), xytext=offset,
                    textcoords="offset points", ha=ha, va=va, color=INK2)

    for ax, key, label in ((axes[0], "selective_risk_macro", "Selective risk (macro)"),
                           (axes[1], "coverage_macro", "Coverage of positives (macro)")):
        draw(ax, key)
        ax.set_xlabel("Share decided automatically")
        ax.set_ylabel(label)
        ax.set_xlim(0, 1)
    name_marginal30(axes[0], "selective_risk_macro", (-5, 5), "right", "bottom")
    # the rules at the layer's workload lie close together in (b), so that corner is drawn again larger
    zoom = axes[1].inset_axes([0.06, 0.06, 0.44, 0.42])
    draw(zoom, "coverage_macro")
    zoom.set_xlim(0.699, 0.719)
    zoom.set_ylim(0.921, 0.950)
    zoom.set_xticks([0.70, 0.71])
    zoom.set_yticks([0.93, 0.94])
    zoom.xaxis.tick_top()
    zoom.yaxis.tick_right()
    for spine in zoom.spines.values():
        spine.set_visible(True)
    name_marginal30(zoom, "coverage_macro", (0, -5), "center", "top")
    axes[1].indicate_inset_zoom(zoom, edgecolor=MUTED)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Selective risk (macro, log scale)")
    axes[0].grid(True, which="minor", color=GRID, linewidth=0.3)
    axes[0].set_title("(a)", loc="left")
    axes[1].set_title("(b)", loc="left")
    handles = [Line2D([], [], color=style[r][0], marker=style[r][1], linewidth=1.6, markersize=5, label=lab)
               for r, lab in (("layer", "Conformal layer, α varied"),
                              ("band", "Probability band, the same share on every statement"),
                              ("marginal", "Marginal rule, α varied"))]
    handles += [Line2D([], [], color=INDIGO, marker="D", linestyle="none", markersize=5,
                       label="H3's comparator, each statement at the layer's rate"),
                Line2D([], [], marker="o", color=INK, markerfacecolor="none", linestyle="none", markersize=9,
                       label="Frozen rule"),
                Line2D([], [], marker="o", color=MUTED, markerfacecolor="white", linestyle="none", markersize=5,
                       label="Some statements uncalibrated"),
                Line2D([], [], color=INK2, linewidth=0.7, linestyle=(0, (4, 3)), label="The layer's workload")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout()
    layer = next(p for p in curves["layer"] if frozen["layer"](p))
    band30 = next(p for p in curves["band"] if p["share"] == 0.30)
    low_alpha = next(p for p in curves["layer"] if p["alpha_pos"] == 0.05)
    rules = post["workload"]
    save(fig, out, "fig10_risk_coverage",
         "Selective risk (a) and coverage of positives (b) on fold 10, against the share of statement-by-record "
         "answers made automatically. Each rule was fitted on fold 9 at every point of a grid fixed before fold 10 "
         f"was opened: the layer at {len(curves['layer'])} pairs of levels, the marginal rule at "
         f"{len(curves['marginal'])} levels, and a probability band that flags the same share of fold 9 records on "
         "every statement. Ringed: the frozen layer, the marginal rule at H1's level, and H3's comparator, which "
         "flags each statement at the layer's own rate and so lies off the band's curve. At the layer's workload "
         "(dashed line) the grid points nearest it, the band at 0.30 of fold 9 and the marginal rule at α = 0.30, "
         f"cover {band30['coverage_macro']:.4f} and {marginal30['coverage_macro']:.4f} against the layer's "
         f"{layer['coverage_macro']:.4f}, with selective risk {band30['selective_risk_macro']:.4f} and "
         f"{marginal30['selective_risk_macro']:.4f} against {layer['selective_risk_macro']:.4f} (a reading of grid "
         "points made after the results). The layer does not add coverage there. It answers \"yes\" automatically "
         f"({rules['layer']['automated_yes']} times, {rules['layer']['automated_yes_right']} of them right), and no "
         "statement falls below 0.80, where one does under each of the other rules. The hollow layer point is "
         f"α = 0.05, at which {len(low_alpha['uncalibrated_pos'])} statements have too few calibration positives for "
         "a finite threshold. Risk on a log scale; macro over the 18 statements.", tight=False)


def fig11_resplits(ev, out):
    resplits = ev["resplits"]
    hist = np.array(resplits["misses_hist"])
    # the valid layer model, exactly: calibration coverage follows its Beta law, fold 10 hits are binomial
    p = []
    for r in ev["statements"]:
        n9, n10 = r["positives_fold9"], r["positives_fold10"]
        rank_low = math.floor((n9 + 1) * data.ALPHA_POSITIVE)
        k = np.arange(n10 + 1)
        p.append(betabinom.pmf(k, n10, n9 + 1 - rank_low, rank_low)[k / n10 < data.fifth_percentile(n9)].sum())
    dist = np.array([1.0])
    for q in p:
        dist = np.convolve(dist, [1 - q, q])
    kmax = 9
    mean_model = float(np.sum(np.arange(len(dist)) * dist))
    p95_model = int(np.searchsorted(np.cumsum(dist), 0.95))
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    xs = np.arange(kmax)
    observed = np.zeros(kmax)
    observed[:len(hist)] = hist
    ax.bar(xs, observed, width=0.7, color=GREEN, edgecolor="white", linewidth=0.6,
           label=f"Observed, {hist.sum()} re-splits (mean {np.sum(np.arange(len(hist)) * hist) / hist.sum():.2f})")
    ax.plot(xs, 100 * dist[:kmax], color=INDIGO, marker="D", markersize=5, linewidth=1.4,
            label=f"Model of a valid layer, exact (mean {mean_model:.2f})")
    ax.axvline(4.5, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(4.6, ax.get_ylim()[1] * 0.97, "at most four\nallowed", color=INK2, va="top")
    ax.set_xticks(xs)
    ax.set_xlabel("Statements below their Beta 5th percentile (misses)")
    ax.set_ylabel("Splits (of 100)")
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="lower right", bbox_to_anchor=(1.0, 1.0))
    mean_observed = float(np.sum(np.arange(len(hist)) * hist) / hist.sum())
    save(fig, out, "fig11_resplits",
         "Misses per split over the 100 re-splits of folds 9 and 10 (green), against the distribution "
         "a binomial model predicts for a valid layer (indigo). Compare the two shapes: the re-splits "
         f"give a mean of {mean_observed:.2f} misses and a 95th percentile of {resplits['misses_p95']:.2f}; the model gives "
         f"{mean_model:.2f} and {p95_model}. The model is the one that fixed k = 4, computed here exactly "
         "rather than simulated: each statement's calibration coverage is Beta(n + 1 − l, l) at its fold 9 "
         "count and its fold 10 hits are binomial. The splits share records, so this is a consistency "
         f"check, not an independent test; {resplits['accepted']} of {resplits['draws']:,} draws met the "
         "nine-positive floor on both sides.", tight=False)


METHODS = {"C0": "FIR, Kaiser (the conversion used)", "C1": "FIR, Kaiser, zero padding",
           "C2": "FIR, Hamming", "C3": "FIR, decimate", "C4": "FFT resample",
           "C5": "IIR decimate", "C6": "Every fifth sample, no filter"}
SIX = ("LAO/LAE", "ISCIN", "LPFB", "ISCLA", "RVH", "LNGQT")


def fig12_conversion(check, diagnosis, out):
    changed = {r["statement"]: (r["kept_pairs"], r["changed"]) for r in check["changed"]}
    # shares to three decimals of a percent and lags to four decimals, as reported
    interior = {c["id"]: round(100 * c["within1"]["interior"] / c["total"]["interior"], 3)
                for c in diagnosis["methods"]["candidates"]}
    lag = [(lead, round(v, 4)) for lead, v in zip(resample.LEADS, diagnosis["methods"]["gain_lag"]["lag"])]
    fig = plt.figure(figsize=(FULL, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.25, 1.0], hspace=0.62, wspace=0.55)
    ax = fig.add_subplot(gs[0, :])
    names = list(changed)
    share = np.array([100 * changed[s][1] / changed[s][0] for s in names])
    over = share > 1.0
    x = np.arange(len(names))
    ax.bar(x, share, width=0.72, color=[GOLD if o else GREEN for o in over], edgecolor="white", linewidth=0.6)
    ax.axhline(1.0, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(len(names) - 0.5, 1.03, "mark (a): at most 1%", ha="right", va="bottom", color=INK)
    ax.set_xticks(x, names, rotation=60, ha="right", rotation_mode="anchor")
    for label in ax.get_xticklabels():
        if label.get_text() in SIX:
            label.set_fontweight("bold")
            label.set_color(INK)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("Sets changed (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=GOLD, label="Over 1%"), Patch(color=GREEN, label="Within 1%")], loc="upper right", ncol=2)
    ax.set_title("(a) PTB-XL folds 9 and 10 through the conversion: answers changed", loc="left")
    ax = fig.add_subplot(gs[1, 0])
    keys = list(METHODS)
    vals = np.array([interior[k] for k in keys])
    yy = np.arange(len(keys))
    ax.barh(yy, vals, height=0.62, color=[GREEN if k == "C0" else MUTED for k in keys], edgecolor="white")
    for yi, v in zip(yy, vals):
        ax.text(v + 1.5, yi, f"{v:.1f}%", va="center", color=INK2)
    ax.axvline(99.9, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(97.5, 3.0, "pass bar\n99.9%", ha="right", va="center", color=INK)
    ax.set_yticks(yy, [METHODS[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Samples within 1 µV of PTB-XL's 100 Hz file (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("(b) Rebuilding the 100 Hz files", loc="left")
    ax = fig.add_subplot(gs[1, 1])
    leads = [lead for lead, _ in lag]
    lags = np.array([v for _, v in lag])
    xl = np.arange(len(leads))
    ax.scatter(xl, lags, s=30, color=GREEN, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axhline(0.1, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(len(leads) - 0.6, 0.0996, "limit 0.1", ha="right", va="top", color=INK)
    ax.set_xticks(xl, leads, rotation=90)
    ax.set_ylim(0.095, 0.115)
    ax.set_ylabel("Lag (100 Hz samples)")
    ax.grid(axis="x", visible=False)
    ax.set_title("(c) Lag of the conversion, per lead", loc="left")
    save(fig, out, "fig12_conversion",
         "The conversion check and what the diagnosis found. (a) PTB-XL's own 500 Hz files for folds 9 and "
         "10, converted the way Georgia's would be and scored by the frozen model: the share of each "
         "statement's 4,302 prediction sets that differ from those on PTB-XL's 100 Hz files. Look at the "
         f"bars above the line: {int(over.sum())} of 18 statements changed more than the 1% the check "
         f"allowed (largest {share.max():.2f}%), {sum(c for _, c in changed.values())} sets in all; "
         "the six statements that map to Georgia are in bold, and five of them are over. (b) Seven "
         "standard downsampling methods applied to fold 9's 500 Hz files: none rebuilds the 100 Hz files, "
         f"the best reaching {vals.max():.1f}% of samples against a pass bar of 99.9%. (c) The conversion "
         f"used runs late against the 100 Hz files by {lags.min():.4f} to {lags.max():.4f} of a 100 Hz "
         "sample (about 1.1 ms) on all 12 leads, beyond the 0.1 limit fixed in advance; the estimator "
         "reads low, so the true lag is if anything larger. No cause was traced, so H4 is not judged.", tight=False)


def fig13_georgia(ev, out):
    rows = ev["per_statement"]
    n_rec = ev["records_scored"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.9), sharey=True)
    y = np.arange(len(rows))
    labels = [f"{r['statement']} ({r['positives_scored']:,})" for r in rows]
    coverage = np.array([r["layer"]["coverage"] for r in rows])
    coverage_cp = np.array([r["layer"]["coverage_cp"] for r in rows])
    abstention = np.array([r["layer"]["flagged_records"] / n_rec for r in rows])
    abstention_cp = np.array([clopper_pearson(r["layer"]["flagged_records"], n_rec) for r in rows])
    for ax, v, ci in ((axes[0], coverage, coverage_cp), (axes[1], abstention, abstention_cp)):
        ax.hlines(y, ci[:, 0], ci[:, 1], color=GREEN, linewidth=2)
        ax.scatter(v, y, s=34, color=GREEN, edgecolor="white", linewidth=0.6, zorder=3)
        ax.grid(axis="y", visible=False)
    axes[0].axvline(0.90, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    axes[0].text(0.902, len(rows) - 0.55, "nominal 0.90", color=INK2, va="bottom")
    axes[0].set_xlim(0.70, 1.005)
    axes[0].set_xlabel("Layer coverage of positives")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel(f"Layer abstention (share of {n_rec:,} records)")
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    axes[0].set_title("(a)", loc="left")
    axes[1].set_title("(b)", loc="left")
    fig.text(0.0, 1.0, "Georgia: the six diagnoses it shares with PTB-XL", ha="left",
             va="bottom", color=INK2, fontweight="bold")
    fig.tight_layout()
    below = [r["statement"] for r in rows if r["layer"]["coverage"] < 0.90]
    high_below = [r["statement"] for r in rows if r["layer"]["coverage_cp"][1] < 0.90]
    save(fig, out, "fig13_georgia",
         "The frozen system on Georgia, described and not validated: the conversion check met only one of its two marks, "
         "so H4 is not judged and nothing here is evidence about transfer. (a) The layer's coverage of "
         "positives for the six statements that map to Georgia (positives in brackets), with exact "
         "Clopper-Pearson 95% intervals over records. Look at where each interval sits against the "
         f"nominal 0.90: {', '.join(below)} have point estimates below it, and the upper bounds of "
         f"{' and '.join(high_below)} are below it too. (b) The share of all {n_rec:,} scored records the "
         "layer flags for review on each statement, with the same intervals (narrow at this size). "
         "Georgia has no patient identifier, so the intervals treat records as independent and may be "
         "too narrow. No fold 10 value is shown and no difference is computed.", tight=False)


def fig14_worked_example(results, out):
    names, scores, labels, ecg_ids, layer = fold9(results)
    # a score at or above L puts yes in the set, a score at or below U puts no in it
    lower, upper = 1.0 - layer.q_pos, layer.q_neg
    yes, no = scores >= lower, scores <= upper
    code = yes.astype(int) + 2 * no.astype(int)
    # the record: first by ecg_id with exactly one target label, answered yes on it, flagged on two or more
    pick = None
    for i in np.argsort(ecg_ids, kind="stable"):
        pos = np.flatnonzero(labels[i])
        if len(pos) == 1 and code[i, pos[0]] == 1 and (code[i] == 3).sum() >= 2:
            pick = i
            break
    j_pos = int(np.flatnonzero(labels[pick])[0])
    flagged = [j for j in range(len(names)) if code[pick, j] == 3][:2]
    j_no = next(j for j in range(len(names)) if code[pick, j] == 2)
    show = [j_pos] + flagged + [j_no]
    ecg = int(ecg_ids[pick])
    set_name = {1: "{yes}", 2: "{no}", 3: "{yes, no}", 0: "{ }"}
    meaning = {1: "answered yes", 2: "answered no", 3: "flagged for review", 0: "flagged for review"}
    fig = plt.figure(figsize=(FULL, 5.0))
    ax = fig.add_axes([0.12, 0.42, 0.56, 0.50])
    xmin, xmax = 1e-7, 1 - 1e-3
    for row, j in enumerate(show):
        lo, hi, s = lower[j], upper[j], scores[pick, j]
        ax.fill_betweenx([row - 0.3, row + 0.3], xmin, lo, color="#eceeed", linewidth=0)
        ax.fill_betweenx([row - 0.3, row + 0.3], lo, hi, color="#f3e6bd", linewidth=0)
        ax.fill_betweenx([row - 0.3, row + 0.3], hi, xmax, color="#d2ebe3", linewidth=0)
        ax.plot([lo, lo], [row - 0.3, row + 0.3], color=INK2, linewidth=0.8)
        ax.plot([hi, hi], [row - 0.3, row + 0.3], color=INK2, linewidth=0.8)
        ax.scatter([s], [row], s=70, marker="v", color=INK, zorder=4, clip_on=False)
        ax.annotate(f"score {s:.2g}", (s, row), xytext=(0, 10), textcoords="offset points", ha="center",
                    va="bottom", color=INK)
        c = code[pick, j]
        label = "labelled positive" if labels[pick, j] else "not labelled"
        ax.text(1.03, row, f"{set_name[c]}: {meaning[c]}\n({label})", va="center", ha="left", color=INK,
                transform=ax.get_yaxis_transform(), fontweight="bold" if c == 3 else "normal")
    ax.set_xscale("logit")
    ax.set_xlim(xmin, xmax)
    ax.set_xticks([1e-6, 1e-4, 1e-2, 0.5, 0.99], ["10⁻⁶", "10⁻⁴", "0.01", "0.5", "0.99"])
    ax.minorticks_off()
    ax.set_ylim(len(show) - 0.45, -0.75)
    ax.set_yticks(range(len(show)), [names[j] for j in show])
    ax.set_xlabel("Model score (logit scale: both ends stretched)")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(xmin, -0.62, f"PTB-XL record {ecg} (fold 9), four of its 18 statements", ha="left", va="center", color=INK2)
    ax.legend(handles=[Patch(color="#eceeed", label="{no}: below L"),
                       Patch(color="#f3e6bd", label="{yes, no}: L to U"),
                       Patch(color="#d2ebe3", label="{yes}: above U")],
              loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=3, handletextpad=0.4, columnspacing=1.0)
    ax2 = fig.add_axes([0.0, 0.0, 1.0, 0.25])
    ax2.axis("off")
    lines = [
        ("L", "1 − q_pos, from the calibration positives (α = 0.10): \"yes\" is in the set if score ≥ L."),
        ("U", "q_neg, from the calibration negatives (α = 0.01): \"no\" is in the set if score ≤ U."),
        ("{yes}, {no}", "one answer only: the statement is answered automatically."),
        ("{yes, no}", "both answers are plausible: the statement is flagged for review."),
        ("{ }", "would need a score below L and above U at once: impossible here, as L < U."),
    ]
    for i, (k, v) in enumerate(lines):
        yy = 1.0 - i * 0.2
        ax2.text(0.0, yy, k, transform=ax2.transAxes, ha="left", va="top", fontweight="bold", color=INK)
        ax2.text(0.15, yy, v, transform=ax2.transAxes, ha="left", va="top", color=INK)
    gap = float((upper - lower).min())
    shown = ", ".join(f"{names[j]} {set_name[code[pick, j]]}" for j in show)
    others_yes = [names[j] for j in range(len(names)) if code[pick, j] == 1 and j != j_pos]
    save(fig, out, "fig14_worked_example",
         f"How the layer decides, for one PTB-XL record (ecg_id {ecg}, a fold 9 calibration record). For "
         "each statement the frozen thresholds cut the score axis at two edges: L, set by the calibration "
         "positives, and U, set by the calibration negatives. Follow each score marker to its zone: "
         f"{shown}. A flagged statement goes to a reader; the others are answered automatically. Of the "
         "four possible sets, the empty one would need a score below L and above U at once, which cannot "
         f"happen because L is below U on every statement (smallest gap {gap:.3f}). Four of the record's "
         "18 statements are shown, chosen by a fixed rule: the first fold 9 record, by ecg_id, with exactly "
         "one target label, answered yes on it, and flagged on at least two statements"
         + (f"; it is also answered yes on {', '.join(others_yes)}, which it is not labelled with." if others_yes else "."),
         tight=False)


# the order in which rules were fixed and data were first read
EVENTS = [
    ("rule", "Research questions, H1 to H4 with their decision rules, k = 4, the two α levels\n"
             "and the 18 statements (chosen from label counts only)"),
    ("data", "Folds 1 to 8: four training arms compared, one model selected"),
    ("rule", "A4's reading rule"),
    ("rule", "Calibration decisions: comparators, seeds, band shape, Platt form"),
    ("data", "Fold 9 opened: layer and comparators calibrated, frozen and hashed"),
    ("rule", "Reading rule for the comparator band's premise, then its reading on fold 9's scores"),
    ("rule", "Fold 10 evaluation rules: intervals, H2's ρ test, the re-splits"),
    ("data", "Fold 10's 100 Hz signals scored once: H1 to H3 and A4 read by their rules"),
    ("rule", "Transfer rules: H4's measure, the conversion, the conversion check and its marks"),
    ("data", "PTB-XL 500 Hz files: ×10 control, then the conversion check (one of two marks met)"),
    ("rule", "Diagnosis rules: where to look for a preprocessing error, fixes by mechanism only"),
    ("data", "Diagnosis on fold 9's files: no error found to correct"),
    ("rule", "H4 not judged; Georgia to be scored once and only described"),
    ("data", "Georgia opened once and scored"),
    ("rule", "Georgia's descriptive evaluation fixed"),
    ("data", "Georgia's figures computed and described"),
]
BEFORE_REPOSITORY = 2


def fig15_rules_order(out):
    n = len(EVENTS)
    fig, ax = plt.subplots(figsize=(FULL, 0.36 * n + 0.5))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.4, -2.3)
    ax.plot([0.035, 0.035], [0, n - 1], color=AXIS, linewidth=1.2, zorder=1)
    for i, (kind, label) in enumerate(EVENTS):
        c, mk = (GREEN, "s") if kind == "rule" else (INDIGO, "o")
        # steps 1 and 2 come before the development repository: drawn hollow, recorded in dated documents written before it
        early = i < BEFORE_REPOSITORY
        ax.scatter([0.035], [i], s=70, marker=mk, facecolor="white" if early else c,
                   edgecolor=c if early else "white", linewidth=1.4 if early else 0.8, zorder=3)
        ax.text(0.07, i, f"{i + 1}.  {label}", va="center", ha="left", color=INK,
                fontweight="bold" if kind == "data" else "normal")
    ax.legend(handles=[Line2D([], [], marker="s", color=GREEN, linestyle="none", markersize=7, label="Rule fixed and committed"),
                       Line2D([], [], marker="o", color=INDIGO, linestyle="none", markersize=7,
                              label="Data read for the first time (bold)"),
                       Line2D([], [], marker="s", markerfacecolor="white", markeredgecolor=AXIS, linestyle="none",
                              markersize=7, label="Hollow: before the repository, in dated documents")],
              loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2)
    save(fig, out, "fig15_rules_order",
         "The order in which the rules were fixed and the data were opened, from the first step to the "
         "last. Read down the line: every green square, a rule, comes before the indigo circle that first "
         "reads the data it governs. Fold 10 and Georgia were each opened once, after their rules. Steps 1 "
         "and 2 (hollow) come before the development repository began and rest on dated documents "
         "written before it; the order of every later step is the order of commits in the development "
         "repository's history, checked step by step.", tight=False)


# coverage by sex and age group on fold 10, examined after the test

GROUP_LABELS = {"all": "All", "male": "Men", "female": "Women", "under 60": "Under 60",
                "60 to 74": "60 to 74", "75 and over": "75 and over"}


def fig17_groups(groups, out):
    # each value to four decimals, as reported
    table = {rule: {g: {"positives": r["positives"],
                        "coverage": [round(x, 4) for x in [r["coverage"], *r["coverage_interval"]]],
                        "sent": [round(x, 4) for x in [r["records_flagged"], *r["records_flagged_interval"]]]}
                    for g, r in rows.items()}
             for rule, rows in groups["table"].items()}
    names = list(GROUP_LABELS)
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(FULL, 2.05), sharey=True,
                                  gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.12})
    fig.subplots_adjust(left=0.17, right=0.975)
    y = np.arange(len(names))
    offset = {"layer": -0.16, "marginal": 0.16}
    style = {"layer": dict(marker="o", s=34, facecolor="white", edgecolor=GREEN, linewidth=1.3),
             "marginal": dict(marker="s", s=18, color=CHARCOAL, edgecolor="none")}
    colour = {"layer": GREEN, "marginal": CHARCOAL}
    for a, key in ((ax, "coverage"), (axb, "sent")):
        for rule in ("layer", "marginal"):
            v = np.array([table[rule][g][key] for g in names])
            a.hlines(y + offset[rule], v[:, 1], v[:, 2], color=colour[rule], linewidth=1.6, zorder=2)
            a.scatter(v[:, 0], y + offset[rule], zorder=3, **style[rule])
        for b in (0.5, 2.5):
            a.axhline(b, color=AXIS, linewidth=0.8)
        a.grid(axis="y", visible=False)
    ax.axvline(0.90, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.895, -0.55, "target 0.90", color=INK2, ha="right", va="bottom")
    ax.set_xlim(0.6, 1.005)
    ax.set_xlabel("(a) Coverage of the rare positives\n(covered unless the set is {no})")
    axb.set_xlim(0, 1.02)
    axb.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    axb.set_xlabel("(b) Share of records sent to a person")
    axb.tick_params(axis="y", length=0)
    ax.set_yticks(y, [f"{GROUP_LABELS[g]} ({table['layer'][g]['positives']})" for g in names])
    ax.set_ylim(len(names) - 0.45, -0.75)
    handles = [Line2D([], [], color=GREEN, marker="o", markersize=6, markerfacecolor="white",
                      markeredgewidth=1.3, label=RULE_STYLE["layer"][2]),
               Line2D([], [], color=CHARCOAL, marker="s", markersize=4.5, markeredgecolor="none",
                      label=RULE_STYLE["marginal"][2])]
    axb.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2,
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    layer = table["layer"]
    save(fig, out, "fig17_groups",
         "Coverage of the rare positives by sex and age group on fold 10 (rare positives in brackets), each "
         "group's positives of the 18 statements pooled, examined after the test in groups fixed before any "
         "coverage was computed. (a) Share not answered no; (b) share of the group's records sent to a "
         f"person on at least one statement. The layer covers {layer['under 60']['coverage'][0]:.3f} under 60 "
         f"and {layer['75 and over']['coverage'][0]:.3f} at 75 and over; the marginal rule covers less in every "
         "group and ranks the age groups in the same order. Intervals are 95% patient bootstrap intervals "
         f"({groups['resamples']:,} resamples).", tight=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, help="the PTB-XL cache, for the label counts of figure 1")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = signals.load_cache(args.cache_dir, with_signals=False)
    fold10 = load(results, "fold10_results.json")
    arm_results = load(results, "arm_comparison.json")
    trials = load(results / "arms", "trials.json")["final_search"]
    selected = torch.load(results / "model.pt", map_location="cpu")["trial"]

    fig1_counts(cache, out)
    fig2_coverage(fold10, out)
    fig3_arms(arm_results, out)
    fig4_seeds(load(results / "arms", "seeds.json"), arm_results, out)
    fig5_search(trials, selected, out)
    fig6_abstention(results, out)
    fig7_scores(results, out)
    fig8_fold10_coverage(fold10, out)
    fig9_abstention_prauc(fold10, out)
    fig10_risk_coverage(fold10, load(results, "posthoc_fold10.json"), out)
    fig11_resplits(fold10, out)
    fig12_conversion(load(results, "conversion_check.json"), load(results, "conversion_diagnosis.json"), out)
    fig13_georgia(load(results, "georgia_results.json"), out)
    fig14_worked_example(results, out)
    fig15_rules_order(out)
    fig17_groups(load(results, "groups.json"), out)
    lines = ["# Captions", ""] + [line for name, text in CAPTIONS.items() for line in (f"{name}. {text}", "")]
    (out / "captions.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
