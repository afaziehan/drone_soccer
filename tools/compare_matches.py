#!/usr/bin/env python
"""Cross-match comparison of flight trajectories / performance (RO2, RO3).

Pools data/flight_metrics.csv, movement_windows.csv and trajectories.csv of every
match folder under a results root and writes <root>/cross_match/:

    flight_metrics_all.csv   every flight of every match; agility/control indices
                             recomputed on the pooled data (comparable across matches)
    match_summary.csv        per-match medians, flight counts, primitive time budget,
                             pattern shares, scale information
    match_differences.csv    Kruskal-Wallis test of each metric across matches (+ effect size)
    movement_patterns_pooled.csv   pooled pattern definitions (same clusters for all matches)
    plots/*.png, report.md

Usage:  python tools/compare_matches.py [results_ro]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dsa.config import Config  # noqa: E402
from dsa.flight import PRIMITIVES, VARIATION_METRICS, WINDOW_FEATURES, add_indices, movement_patterns  # noqa: E402
from dsa.plots import INK, INK2, MUTED, STRIKER, _save, plt  # noqa: E402
from dsa.plots_flight import CAT, PRIM_COL  # noqa: E402


def load(root):
    M, W, S, prim = [], [], [], []
    for d in sorted(root.glob("match_*/data/flight_metrics.csv")):
        m = d.parents[1].name
        f = pd.read_csv(d)
        f.insert(0, "match", m)
        M.append(f)
        w = pd.read_csv(d.parent / "movement_windows.csv")
        w.insert(0, "match", m)
        W.append(w)
        s = json.loads((d.parent / "flight_summary.json").read_text())
        s["match"] = m
        g = d.parent / "goal_events.csv"
        s["n_goals"] = len(pd.read_csv(g)) if g.exists() else np.nan
        s["goals_verified"] = (d.parents[1] / "verified_goals.csv").exists()
        S.append(s)
        t = pd.read_csv(d.parent / "trajectories.csv", usecols=["primitive"])
        p = t.primitive.value_counts(normalize=True).reindex(PRIMITIVES).fillna(0)
        p.name = m
        prim.append(p)
    return (pd.concat(M, ignore_index=True), pd.concat(W, ignore_index=True), pd.DataFrame(S),
            pd.DataFrame(prim).add_prefix("time_"))


def eps_squared(H, n):
    return H / ((n ** 2 - 1) / (n + 1)) if n > 1 else np.nan


def main(root="results_ro"):
    root = Path(root)
    out = root / "cross_match"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    cfg = Config()
    M, W, S, PR = load(root)
    matches = sorted(M.match.unique(), key=lambda s: int(s.split("_")[1]))
    print(f"{len(matches)} matches, {len(M)} flights, {len(W)} windows")

    # pooled indices (within-match z-scores are not comparable between matches)
    M = M.rename(columns={"agility_index": "agility_index_within_match",
                          "control_index": "control_index_within_match"})
    M = add_indices(M)
    M.to_csv(out / "flight_metrics_all.csv", index=False)

    # pooled movement patterns: one set of definitions for every match
    Wp, P = movement_patterns(W.drop(columns=[c for c in ("pattern", "pattern_name") if c in W]), cfg)
    P.to_csv(out / "movement_patterns_pooled.csv", index=False)
    pshare = pd.crosstab(Wp.match, Wp.pattern_name, normalize="index").add_prefix("pattern_")

    # per-match summary
    med = M.groupby("match")[VARIATION_METRICS].median().add_prefix("median_")
    sm = (S.set_index("match")[["n_trajectories", "median_flight_s", "total_flight_s", "interpolated_share",
                                "ppm_left", "ppm_right", "focal_px", "camera_dist_left_m", "camera_dist_right_m",
                                "view_angle_deg", "share_constrained", "x_uncertainty_median_m",
                                "size_ratio_median", "n_goals", "goals_verified"]]
          .join(med).join(PR).join(pshare)).loc[matches]
    sm.to_csv(out / "match_summary.csv")

    # differences between matches
    rows = []
    for c in VARIATION_METRICS:
        g = [M.loc[M.match == m, c].dropna() for m in matches]
        g = [x for x in g if len(x) >= 5]
        if len(g) < 2:
            continue
        H, p = kruskal(*g)
        n = sum(len(x) for x in g)
        meds = M.groupby("match")[c].median()
        idx = c.endswith("_index")          # z-scores: mean ~0, CV undefined
        rows.append(dict(metric=c, kruskal_H=H, p=p, epsilon_squared=eps_squared(H, n),
                         between_match_cv=np.nan if idx else meds.std() / abs(meds.mean()),
                         within_match_cv_median=np.nan if idx else M.groupby("match")[c].agg(
                             lambda v: v.std() / abs(v.mean()) if v.mean() else np.nan).median()))
    D = pd.DataFrame(rows).sort_values("epsilon_squared", ascending=False)
    D.to_csv(out / "match_differences.csv", index=False)

    plots(M, sm, P, matches, out / "plots")
    report(out, M, sm, D, P, matches)
    print(f"Done: {out}/report.md")


def plots(M, sm, P, matches, out):
    # 1. key metrics per match
    spec = [("mean_speed_ms", "mean speed (m/s)"), ("p95_acc_ms2", "peak acceleration p95 (m/s²)"),
            ("path_efficiency_1s", "path efficiency (1 s)"), ("jitter_rms_cm", "positional jitter (cm)"),
            ("sparc", "smoothness SPARC"), ("control_index", "control index (pooled z)")]
    fig, axes = plt.subplots(len(spec), 1, figsize=(max(12, 0.45 * len(matches)), 2.6 * len(spec)), sharex=True)
    for ax, (c, lab) in zip(axes, spec):
        data = [M.loc[M.match == m, c].dropna() for m in matches]
        ax.boxplot(data, showfliers=False, widths=0.6, medianprops=dict(color=STRIKER, lw=2),
                   boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        ax.axhline(M[c].median(), color=INK2, lw=0.8, ls="--")
        ax.set_ylabel(lab, fontsize=9)
    axes[-1].set_xticks(range(1, len(matches) + 1), [m.split("_")[1] for m in matches], fontsize=8)
    axes[-1].set_xlabel("match (dashed line = pooled median)")
    fig.suptitle("Flight performance per match (one box = all flights of a match)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out / "01_metrics_per_match.png")

    # 2. primitive time budget per match
    fig, ax = plt.subplots(figsize=(max(12, 0.45 * len(matches)), 5))
    bottom = np.zeros(len(matches))
    for p in PRIMITIVES:
        v = sm[f"time_{p}"].to_numpy() * 100
        ax.bar(range(len(matches)), v, bottom=bottom, color=PRIM_COL[p], label=p, width=0.8,
               edgecolor="white", linewidth=1)
        bottom += v
    ax.set_xticks(range(len(matches)), [m.split("_")[1] for m in matches], fontsize=8)
    ax.set_xlim(-0.6, len(matches) - 0.4)
    ax.set_ylabel("share of flight time (%)")
    ax.set_xlabel("match")
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Movement-primitive time budget per match", loc="left", pad=30)
    _save(fig, out / "02_primitives_per_match.png")

    # 3. pooled pattern shares per match
    pc = [c for c in sm.columns if c.startswith("pattern_")]
    if pc and len(P):
        order = [f"pattern_{n}" for n in P.sort_values("pattern").name if f"pattern_{n}" in pc]
        fig, ax = plt.subplots(figsize=(max(12, 0.45 * len(matches)), 5))
        bottom = np.zeros(len(matches))
        for i, c in enumerate(order):
            v = sm[c].fillna(0).to_numpy() * 100
            ax.bar(range(len(matches)), v, bottom=bottom, color=CAT[i % len(CAT)], label=c[8:], width=0.8,
                   edgecolor="white", linewidth=1)
            bottom += v
        ax.set_xticks(range(len(matches)), [m.split("_")[1] for m in matches], fontsize=8)
        ax.set_xlim(-0.6, len(matches) - 0.4)
        ax.set_ylabel("share of 1.5 s windows (%)")
        ax.set_xlabel("match")
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
        ax.set_title("Movement patterns (pooled definitions) per match", loc="left", pad=60)
        _save(fig, out / "03_patterns_per_match.png")

    # 4. agility vs control, match medians
    g = M.groupby("match")[["agility_index", "control_index"]].median().loc[matches]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.scatter(g.agility_index, g.control_index, s=70, color=STRIKER, edgecolors="white", linewidths=1.5)
    for m, r in g.iterrows():
        ax.annotate(m.split("_")[1], (r.agility_index, r.control_index), xytext=(5, 4),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("median agility index (pooled z)")
    ax.set_ylabel("median control index (pooled z)")
    ax.set_title("Match profiles: agility vs control (median flight)", loc="left")
    _save(fig, out / "04_match_profiles.png")


def report(out, M, sm, D, P, matches):
    L = ["# Cross-match comparison: flight trajectories and performance\n",
         f"{len(matches)} matches, {len(M)} reconstructed flights "
         f"({M.duration_s.sum() / 60:.0f} min of flight).\n"]
    nv = int(sm.goals_verified.sum())
    L.append(f"Goal counts are hand-verified for {nv} of {len(matches)} matches; the rest are raw ring-light "
             "candidates (false positives possible). Flight roles (goal-scoring / attempt) inherit that "
             "uncertainty. The RO1–RO3 flight metrics themselves do not depend on goal verification.\n")
    L.append("**Geometry:** a pinhole camera is calibrated per match from the 6 m ring separation "
             f"(camera {sm.camera_dist_left_m.median():.1f} m from the near ring and "
             f"{sm.camera_dist_right_m.median():.1f} m from the far ring, viewing the field "
             f"{sm.view_angle_deg.median():.0f}° off its axis, medians). Because the view is so oblique, the "
             "along-field position of a drone that is off the centre line is uncertain (median ±"
             f"{sm.x_uncertainty_median_m.median():.1f} m within the 4 m wide footprint). Heights and "
             "dimensionless metrics are much less affected.\n")
    L.append("## Per-match summary (medians per flight)\n")
    cols = ["n_trajectories", "n_goals", "view_angle_deg", "median_mean_speed_ms", "median_p95_acc_ms2",
            "median_path_efficiency_1s", "median_jitter_rms_cm", "median_sparc", "time_hover"]
    L.append("| match | " + " | ".join(cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for m, r in sm.iterrows():
        L.append(f"| {m} | " + " | ".join(
            f"{r[c]:.2f}" if isinstance(r[c], (float, np.floating)) and np.isfinite(r[c]) else str(r[c])
            for c in cols) + " |")
    L.append("\n## Do matches differ? (Kruskal-Wallis across matches)\n")
    L.append("ε² is the effect size: about 0.01 small, 0.08 medium, 0.26 large.\n")
    L.append("| metric | H | p | ε² | between-match CV of medians | typical within-match CV |")
    L.append("|---|---|---|---|---|---|")
    for r in D.itertuples():
        L.append(f"| {r.metric} | {r.kruskal_H:.1f} | {r.p:.2g} | {r.epsilon_squared:.3f} | "
                 f"{r.between_match_cv:.2f} | {r.within_match_cv_median:.2f} |")
    L.append("\nWithin-match variation between flights is larger than between-match variation for most metrics. "
             "So control performance differs more from flight to flight than from match to match."
             if (D.within_match_cv_median > D.between_match_cv).mean() > 0.5 else
             "\nFor most metrics, between-match variation is comparable to or larger than within-match variation.")
    if len(P):
        L.append(f"\n## Pooled movement patterns (k = {len(P) - 1} moving clusters + hover, silhouette "
                 f"{P.silhouette.iloc[0]:.2f})\n")
        L.append("| pattern | share | " + " | ".join(WINDOW_FEATURES) + " |")
        L.append("|---" * (len(WINDOW_FEATURES) + 2) + "|")
        for r in P.itertuples():
            L.append(f"| P{r.pattern}: {r.name} | {100 * r.share:.0f}% | " +
                     " | ".join(f"{getattr(r, c):.2f}" for c in WINDOW_FEATURES) + " |")
    L.append("\n## Figures\n")
    for f in sorted((out / "plots").glob("*.png")):
        L.append(f"![{f.stem}](plots/{f.name})\n")
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
