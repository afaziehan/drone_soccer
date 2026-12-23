"""Charts for the research objectives (RO1 trajectories, RO2 performance, RO3 patterns).

Colours: role colours as in plots.py (goal-scoring flight = blue, attempt without goal
= orange, other flights = grey). Movement primitives and movement patterns use the
validated categorical slots in fixed order.
"""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from .flight import FEATURE_HELP, PRIMITIVES, WINDOW_FEATURES, _runs
from .plots import (INK, INK2, MISS, MUTED, RING, STRIKER, _ref_rgb, _ring_patch, _save, plt)

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
PRIM_COL = dict(zip(PRIMITIVES, CAT))
ROLE_COL = {"goal-scoring": STRIKER, "attempt, no goal": MISS, "other": MUTED}
ROLES = list(ROLE_COL)
SPEED_CMAP = plt.get_cmap("Blues")


def _lc(x, y, c, cmap=None, norm=None, colors=None, lw=1.5, alpha=1.0):
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
    if colors is not None:
        return LineCollection(seg, colors=colors[:-1], linewidths=lw, alpha=alpha)
    lc = LineCollection(seg, cmap=cmap, norm=norm, linewidths=lw, alpha=alpha)
    lc.set_array(np.asarray(c)[:-1])
    return lc


# --------------------------------------------------------------------------- RO1
def trajectories_on_frame(T, ref, rings, out):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.imshow(_ref_rgb(ref, dim=0.45))
    ax.grid(False)
    norm = plt.Normalize(0, np.nanpercentile(T.speed_ms, 97))
    for _, d in T.groupby("traj_id"):
        x, y, v, m = d.x_px.to_numpy(), d.y_px.to_numpy(), d.speed_ms.to_numpy(), d.measured.to_numpy()
        ax.plot(x, y, color=MUTED, lw=0.6, ls=":", alpha=0.7)        # interpolated gaps show through
        seg_ok = m[:-1] & m[1:]
        for a_, b_ in _runs(seg_ok):
            if b_ - a_ >= 1:
                ax.add_collection(_lc(x[a_:b_ + 1], y[a_:b_ + 1], v[a_:b_ + 1], cmap=SPEED_CMAP, norm=norm,
                                      lw=1.2, alpha=0.9))
    for r in rings:
        _ring_patch(ax, r.cx, r.cy, r.major, lw=2.5)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SPEED_CMAP)
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes("right", size="2%", pad=0.08)   # colorbar exactly as tall as the image
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("speed (m/s)")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"RO1 Reconstructed flight trajectories: {T.traj_id.nunique()} flights, coloured by speed "
                 "(dotted = interpolated gap)",
                 loc="left", fontsize=14)
    _save(fig, out)


def trajectory_examples(T, M, geom, out, n=6):
    top = M.sort_values("duration_s", ascending=False).head(n)
    fig, axes = plt.subplots(len(top), 2, figsize=(15, 2.6 * len(top)),
                             gridspec_kw=dict(width_ratios=[1.3, 1]))
    axes = np.atleast_2d(axes)
    for i, ((a1, a2), r) in enumerate(zip(axes, top.itertuples())):
        d = T[T.traj_id == r.traj_id]
        cols = np.array([PRIM_COL[p] for p in d.primitive])
        a1.add_collection(_lc(d.X_m.to_numpy(), d.Z_m.to_numpy(), None, colors=cols, lw=2.2))
        a1.scatter(d.X_m.iloc[0], d.Z_m.iloc[0], s=64, c="white", edgecolors=INK, zorder=5)
        a1.scatter([0, geom.length_m], [0, 0], s=120, marker="o", facecolors="none", edgecolors=RING, lw=2.5)
        a1.set_xlim(min(-0.2, d.X_m.min() - 0.1), max(geom.length_m + 0.2, d.X_m.max() + 0.1))
        a1.set_ylim(d.Z_m.min() - 0.15, d.Z_m.max() + 0.15)
        a1.set_ylabel("height vs goal (m)")
        a1.set_title(f"flight {r.traj_id} ({r.flight_role}), {r.duration_s:.1f} s, {r.path_length_m:.1f} m",
                     loc="left", fontsize=10)
        t = d.time_s - d.time_s.iloc[0]
        a2.plot(t, d.speed_ms, color=STRIKER, lw=1.6, label="speed (m/s)")
        a2.plot(t, d.Z_m, color=INK2, lw=1.2, ls="--", label="height (m)")
        a2.set_ylabel("m/s | m")
    axes[-1, 0].set_xlabel("along-field position X (m, 0 = left ring)")
    axes[-1, 1].set_xlabel("time in flight (s)")
    handles = [plt.Line2D([], [], color=PRIM_COL[p], lw=3) for p in PRIMITIVES]
    handles += [plt.Line2D([], [], color=STRIKER, lw=1.6), plt.Line2D([], [], color=INK2, lw=1.2, ls="--")]
    fig.legend(handles, PRIMITIVES + ["speed (m/s)", "height (m)"], loc="upper center", ncol=8,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("RO1 Longest reconstructed flights: path in field coordinates (coloured by movement "
                 "primitive) and kinematics", x=0.01, ha="left", y=1.03, fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def kinematics_distributions(T, out):
    spec = [("speed_ms", "speed (m/s)"), ("acc_ms2", "acceleration (m/s²)"), ("jerk_ms3", "jerk (m/s³)"),
            ("vz_ms", "vertical speed (m/s, + = climb)"), ("turn_rate_dps", "turn rate (°/s)"),
            ("Z_m", "height vs goal (m)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, (c, lab) in zip(axes.flat, spec):
        v = T[c].dropna()
        lo, hi = np.percentile(v, [1, 99])
        ax.hist(v.clip(lo, hi), bins=50, color=STRIKER, edgecolor="white", lw=0.5)
        ax.axvline(v.median(), color=INK, lw=1.2)
        ax.text(0.98, 0.95, f"median {v.median():.2f}\np95 {np.percentile(v, 95):.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=INK2)
        ax.set_xlabel(lab)
    axes[0, 0].set_ylabel("frames")
    axes[1, 0].set_ylabel("frames")
    fig.suptitle("RO1 Per-frame kinematics of all reconstructed flights", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------- RO2
PERF = [("mean_speed_ms", "mean speed (m/s)"), ("p95_speed_ms", "peak speed, p95 (m/s)"),
        ("p95_acc_ms2", "peak acceleration, p95 (m/s²)"), ("rms_jerk_ms3", "RMS jerk (m/s³)"),
        ("path_efficiency_1s", "path efficiency (1 s)"), ("mean_turn_rate_dps", "mean turn rate (°/s)"),
        ("height_std_m", "height variability, SD (m)"), ("hover_share", "share of time hovering"),
        ("hover_rms_cm", "hover drift, RMS (cm)"), ("jitter_rms_cm", "positional jitter (cm)"),
        ("sparc", "smoothness SPARC (→0 smoother)"), ("ldj", "log dimensionless jerk (↑ smoother)")]


def performance_by_role(M, out):
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    rng = np.random.default_rng(0)
    roles = [r for r in ROLES if (M.flight_role == r).any()]
    for ax, (c, lab) in zip(axes.flat, PERF):
        data = [M.loc[M.flight_role == r, c].dropna() for r in roles]
        bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.5))
        for patch, r in zip(bp["boxes"], roles):
            patch.set(facecolor="none", edgecolor=MUTED)
        for k, (v, r) in enumerate(zip(data, roles), 1):
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=ROLE_COL[r], alpha=0.75,
                       edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xticks(range(1, len(roles) + 1))
        ax.set_xticklabels([f"{r}\n(n={len(v)})" for r, v in zip(roles, data)], fontsize=8)
        ax.set_title(lab, fontsize=10, loc="left")
    fig.suptitle("RO2 Flight-performance metrics per flight, by role in play", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def agility_vs_control(M, out):
    fig, ax = plt.subplots(figsize=(9, 7))
    for r in ROLES:
        d = M[M.flight_role == r]
        if len(d):
            ax.scatter(d.agility_index, d.control_index, s=12 + 12 * d.duration_s, color=ROLE_COL[r],
                       alpha=0.8, edgecolors="white", linewidths=0.8, label=f"{r} (n={len(d)})")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    for x, y, t in [(0.98, 0.98, "agile & precise"), (0.02, 0.98, "slow & precise"),
                    (0.98, 0.02, "agile, less controlled"), (0.02, 0.02, "slow, less controlled")]:
        ax.text(x, y, t, transform=ax.transAxes, ha="right" if x > 0.5 else "left",
                va="top" if y > 0.5 else "bottom", color=INK2, fontsize=9)
    ax.set_xlabel("agility index (z: peak speed, acceleration, turn rate)")
    ax.set_ylabel("control index (z: smoothness, jitter, hover drift, efficiency)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9)
    ax.set_title("RO2 Flight performance map (marker size = flight duration)", loc="left", pad=28)
    _save(fig, out)


# --------------------------------------------------------------------------- RO3
def primitives_figure(T, S, TM, fps, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15, 1.1]))
    share = T.primitive.value_counts(normalize=True).reindex(PRIMITIVES).fillna(0)
    ax = axes[0]
    ax.barh(PRIMITIVES[::-1], share[::-1] * 100, color=[PRIM_COL[p] for p in PRIMITIVES[::-1]], height=0.6)
    for k, p in enumerate(PRIMITIVES[::-1]):
        ax.text(share[p] * 100 + 0.8, k, f"{share[p] * 100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_xlabel("share of flight time (%)")
    ax.set_title("Time budget", loc="left")
    ax = axes[1]
    im = ax.imshow(TM.to_numpy(float), cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(PRIMITIVES)), PRIMITIVES, rotation=35, ha="right")
    ax.set_yticks(range(len(PRIMITIVES)), PRIMITIVES)
    for i in range(len(PRIMITIVES)):
        for j in range(len(PRIMITIVES)):
            v = TM.iloc[i, j]
            if np.isfinite(v) and v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.5 else INK)
    ax.set_xlabel("next primitive")
    ax.set_ylabel("from primitive")
    ax.set_title("Transition probabilities", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax = axes[2]
    data = [S.loc[S.primitive == p, "duration_s"] for p in PRIMITIVES]
    bp = ax.boxplot(data, vert=False, showfliers=False, patch_artist=True, widths=0.55,
                    medianprops=dict(color=INK, lw=1.5))
    for patch, p in zip(bp["boxes"], PRIMITIVES):
        patch.set(facecolor=PRIM_COL[p], alpha=0.55, edgecolor=PRIM_COL[p])
    ax.set_yticks(range(1, len(PRIMITIVES) + 1), [f"{p} (n={len(d)})" for p, d in zip(PRIMITIVES, data)])
    ax.set_xlabel("segment duration (s)")
    ax.set_title("Segment durations", loc="left")
    fig.suptitle("RO3 Movement primitives: how the drones are flown", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def patterns_figure(T, W, P, out):
    if P is None or P.empty:
        return
    k = len(P)
    fig = plt.figure(figsize=(4.2 * max(k, 3), 9))
    gs = fig.add_gridspec(2, k, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, :])
    Z = (P[WINDOW_FEATURES] - W[WINDOW_FEATURES].mean()) / W[WINDOW_FEATURES].std().replace(0, 1)
    fig.text(0.01, -0.01, "Features: " + "; ".join(f"{k} = {v}" for k, v in FEATURE_HELP.items()),
             fontsize=8, color=INK2, wrap=True)
    lim = max(1.0, np.nanmax(np.abs(Z.to_numpy())))
    im = ax.imshow(Z.to_numpy(float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(WINDOW_FEATURES)), WINDOW_FEATURES)
    ax.set_yticks(range(k), [f"P{r.pattern}: {r.name}  ({100 * r.share:.0f}%)" for r in P.itertuples()])
    for i in range(k):
        for j, c in enumerate(WINDOW_FEATURES):
            ax.text(j, i, f"{P.iloc[i][c]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(Z.iloc[i, j]) > 0.65 * lim else INK)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="z-score vs all windows")
    ax.set_title(f"Pattern profiles (cell = mean feature value; colour = z-score). "
                 f"k = {k}, silhouette {P.silhouette.iloc[0]:.2f}", loc="left")
    Ti = T.set_index(["traj_id", "frame"])
    rng = np.random.default_rng(1)
    for i, r in enumerate(P.itertuples()):
        a = fig.add_subplot(gs[1, i])
        ws = W[W.pattern == r.pattern]
        for w in ws.iloc[rng.permutation(len(ws))[:40]].itertuples():
            d = Ti.loc[(w.traj_id, slice(w.start_frame, w.end_frame)), ["X_m", "Z_m"]]
            a.plot(d.X_m - d.X_m.iloc[0], d.Z_m - d.Z_m.iloc[0], color=CAT[i % len(CAT)], lw=1, alpha=0.6)
            a.scatter(d.X_m.iloc[-1] - d.X_m.iloc[0], d.Z_m.iloc[-1] - d.Z_m.iloc[0], s=8,
                      color=CAT[i % len(CAT)], alpha=0.8)
        a.scatter([0], [0], s=30, color=INK, zorder=5)
        a.set_aspect("equal", adjustable="datalim")
        a.set_title(textwrap.fill(f"P{r.pattern}: {r.name}", 30), fontsize=10, loc="left")
        a.set_xlabel("ΔX (m)")
        if i == 0:
            a.set_ylabel("ΔZ (m)")
    fig.suptitle("RO3 Movement patterns: k-means clusters of 1.5 s flight windows (bottom: 40 example "
                 "windows each, start at origin, dot = end)", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def control_variation_figure(M, V, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    spec = [("control_index", "control index"), ("agility_index", "agility index"),
            ("jitter_rms_cm", "positional jitter (cm)"), ("p95_speed_ms", "peak speed p95 (m/s)"),
            ("sparc", "smoothness SPARC")]
    Ms = M.sort_values("start_s")
    for ax, (c, lab) in zip(axes.flat, spec):
        for r in ROLES:
            d = Ms[Ms.flight_role == r]
            ax.scatter(d.start_s, d[c], s=14, color=ROLE_COL[r], alpha=0.7, edgecolors="white", linewidths=0.4,
                       label=r)
        roll = Ms.set_index("start_s")[c].rolling(9, center=True, min_periods=4).median()
        ax.plot(roll.index, roll.values, color=INK, lw=1.8, label="rolling median (9 flights)")
        row = V[V.metric == c]
        ax.set_xlabel("flight start (s)")
        ax.set_title(lab, loc="left", fontsize=10, fontweight="bold", pad=16)
        if len(row):   # trend stats on their own line under the title, never on top of the data
            ax.text(0, 1.015, f"Spearman ρ vs time = {row.trend_rho_vs_time.iloc[0]:.2f} "
                    f"(p = {row.trend_p.iloc[0]:.3f})", transform=ax.transAxes, va="bottom", fontsize=9,
                    color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.965))
    ax = axes[1, 2]
    v = V.dropna(subset=["cv"]).sort_values("cv")
    ax.barh(v.metric, v.cv, color=STRIKER, height=0.6)
    for k, x in enumerate(v.cv):
        ax.text(x + 0.01, k, f"{x:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("coefficient of variation between flights")
    ax.set_title("How variable is each metric?", loc="left", fontsize=10, fontweight="bold", pad=16)
    fig.suptitle("RO3 Variation in drone control performance over the match and between flights",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out)


def make_flight_plots(out_dir, R, rings, ref, fps):
    out = Path(out_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    T, M = R["T"], R["M"]
    if T.empty:
        return
    trajectories_on_frame(T, ref, rings, out / "08_ro1_trajectories.png")
    trajectory_examples(T, M, R["geom"], out / "09_ro1_trajectory_examples.png")
    kinematics_distributions(T, out / "10_ro1_kinematics.png")
    performance_by_role(M, out / "11_ro2_flight_performance.png")
    agility_vs_control(M, out / "12_ro2_agility_vs_control.png")
    primitives_figure(T, R["S"], R["TM"], fps, out / "13_ro3_movement_primitives.png")
    patterns_figure(T, R["W"], R["P"], out / "14_ro3_movement_patterns.png")
    control_variation_figure(M, R["V"], out / "15_ro3_control_variation.png")
