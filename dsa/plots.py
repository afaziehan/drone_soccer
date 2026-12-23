"""All charts.  Colours follow one fixed role mapping across every figure:

    striker  -> blue      defenders / other drones -> red
    goal ring -> yellow   unsuccessful attempts    -> orange
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

STRIKER = "#2a78d6"
DEFENDER = "#e34948"
RING = "#eda100"
MISS = "#eb6834"
TRAJ = "#1baf7a"            # schematic trajectory (as in the analysis brief)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
NAVY = "#13223a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False,
})
# sequential blue ramp, light end kept >= step 250 so early points stay visible
TIME_CMAP = LinearSegmentedColormap.from_list("time_blue", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
HALO = [pe.withStroke(linewidth=3.5, foreground="white")]
HALO_DARK = [pe.withStroke(linewidth=3, foreground=NAVY)]


def _ref_rgb(ref_bgr, dim=0.55):
    """Reference frame as a quiet backdrop: desaturated and washed towards white."""
    img = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB).astype(float) / 255
    grey = img.mean(axis=2, keepdims=True)
    img = 0.35 * img + 0.65 * grey
    return np.clip(dim * img + (1 - dim), 0, 1)


def _ring_patch(ax, cx, cy, major, minor=None, colour=RING, lw=3, **kw):
    minor = major * 0.9 if minor is None or not np.isfinite(minor) else minor
    ax.add_patch(Ellipse((cx, cy), minor, major, fill=False, ec=colour, lw=lw, **kw))


def _marker(ax, x, y, label, fc=STRIKER, ec="white", size=15, dark=False, z=6):
    ax.scatter([x], [y], s=size ** 2, c=fc, edgecolors=ec, linewidths=2, zorder=z)
    ax.text(x, y, label, ha="center", va="center", color="white", fontsize=9,
            fontweight="bold", zorder=z + 1)


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def goal_timeline(ring_df, goals, attempts, fps, out):
    rings = [r for r in ring_df.ring.unique()]
    fig, axes = plt.subplots(len(rings) + 1, 1, figsize=(15, 2.4 * (len(rings) + 1)), sharex=True,
                             gridspec_kw=dict(height_ratios=[3] * len(rings) + [2]))
    for ax, rn in zip(axes, rings):
        d = ring_df[ring_df.ring == rn]
        ax.plot(d.time_s, d.red_frac.ffill(), color=MUTED, lw=1)
        g = goals[goals.ring == rn]
        for k, e in enumerate(g.itertuples(), 1):
            ax.axvspan(e.onset_s, e.end_s, color=RING, alpha=0.25, lw=0)
            ax.text(e.onset_s, 1.04, f"G{k}", ha="left", va="bottom", fontsize=8, color=INK2)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("red share\nof hoop")
        ax.set_title(f"{rn.replace('_', ' ').title()}: goal light signal  "
                     f"({len(g)} goal{'s' if len(g) != 1 else ''})", loc="left")
    ax = axes[-1]
    if len(goals):
        ax.step(np.r_[0, goals.onset_s, ring_df.time_s.max()],
                np.r_[0, np.arange(1, len(goals) + 1), len(goals)], where="post", color=STRIKER, lw=2,
                label="cumulative goals")
    if len(attempts):
        miss = attempts[~attempts.success]
        ax.scatter(miss.attempt_time_s, np.full(len(miss), 0.5), marker="x", color=MISS, s=40,
                   label="unsuccessful attempt", zorder=3)
    ax.set_ylabel("goals")
    ax.set_xlabel("match time (s)")
    ax.legend(loc="upper left", ncol=2)
    fig.suptitle("Goal detection from the ring's goal light (white -> red)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, out)


# ---------------------------------------------------------------------------
def _goal_bounds(paths, ring_xy, ring_d, W, H, pad=40):
    xs = np.r_[paths.sx, ring_xy[0] - ring_d, ring_xy[0] + ring_d]
    ys = np.r_[paths.sy, ring_xy[1] - ring_d, ring_xy[1] + ring_d]
    x0, x1 = max(0, np.nanmin(xs) - pad), min(W, np.nanmax(xs) + pad)
    y0, y1 = max(0, np.nanmin(ys) - pad), min(H, np.nanmax(ys) + pad)
    return x0, x1, y0, y1


def _phase_points(g, path):
    def at(f):
        k = (path.frame - f).abs().idxmin()
        return path.loc[k, "sx"], path.loc[k, "sy"]
    pts = {"1": at(g.sequence_start_frame), "2": at(g.approach_start_frame)}
    if np.isfinite(g.closest_defender_frame):
        pts["3"] = at(g.closest_defender_frame)
    else:                                             # no defender: mid-approach
        pts["3"] = at((g.approach_start_frame + g.scoring_frame) / 2)
    pts["4"] = at(g.scoring_frame)
    return pts


def goal_figure(g, paths, ring_df, ref, fps, out, cfg):
    p = paths[paths.goal_no == g.goal_no]
    s = p[p.role == "striker"].sort_values("frame")
    o = p[p.role != "striker"]
    rr = ring_df[(ring_df.ring == g.ring) & (ring_df.frame == g.goal_frame)].iloc[0]
    rd = ring_df[(ring_df.ring == g.ring) & ring_df.major.notna()].major.quantile(0.75)
    ppm = rd / cfg.ring_diameter_m
    H, W = ref.shape[:2]
    # defenders shown: the ones that came within the pressure radius
    pressure = cfg.defender_radius_ring * rd
    j = o.join(s.set_index("frame")[["sx", "sy"]], on="frame", rsuffix="_s", how="inner")
    j["d"] = np.hypot(j.sx - j.sx_s, j.sy - j.sy_s)
    engaged = j[j.d < pressure].track_id.unique()
    # defenders are drawn while the striker is on its final approach (phase 2 -> 4)
    o_eng = o[o.track_id.isin(engaged) & (o.frame >= g.approach_start_frame)
              & (o.frame <= g.scoring_frame + 3)]
    x0, x1, y0, y1 = _goal_bounds(pd.concat([s, o_eng]), (rr.cx, rr.cy), rd, W, H)
    pts = _phase_points(g, s)

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], width_ratios=[1.15, 1], hspace=0.28, wspace=0.12)

    # --- (a) on the stabilised video frame --------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(_ref_rgb(ref))
    ax.grid(False)
    for tid, d in o_eng.groupby("track_id"):
        ax.plot(d.sx, d.sy, color=DEFENDER, lw=1.5, alpha=0.9)
        ax.scatter(d.sx.iloc[-1], d.sy.iloc[-1], s=40, color=DEFENDER, edgecolors="white", zorder=4)
    sc = ax.scatter(s.sx, s.sy, c=s.time_s - g.goal_time_s, cmap=TIME_CMAP, vmin=-cfg.pre_goal_window_s,
                    vmax=0.5, s=14, zorder=5, edgecolors="none")
    ax.plot(s.sx, s.sy, color=STRIKER, lw=2, zorder=4)
    _ring_patch(ax, rr.cx, rr.cy, rr.major if np.isfinite(rr.major) else rd, rr.minor)
    ax.text(rr.cx, rr.cy - 0.75 * rd, "Goal", color=INK, ha="center", fontsize=10, fontweight="bold",
            path_effects=HALO)
    for k, (x, y) in pts.items():
        _marker(ax, x, y, k)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Striker path on the (stabilised) video frame", loc="left")
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("time to goal (s)")

    # --- (b) schematic, in the style of the analysis brief ------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor(NAVY)
    ax.grid(False)
    ax.add_patch(plt.Rectangle((x0 + 8, y0 + 8), x1 - x0 - 16, y1 - y0 - 16, fill=False,
                               ec="#7f8ea3", lw=1.2, ls=(0, (5, 4))))
    ax.plot(s.sx, s.sy, color=TRAJ, lw=2.4, ls=(0, (4, 3)), zorder=3)
    k_last = max(2, len(s) // 25)
    tail = s.iloc[-k_last - 1:]
    ax.annotate("", xy=(tail.sx.iloc[-1], tail.sy.iloc[-1]), xytext=(tail.sx.iloc[0], tail.sy.iloc[0]),
                arrowprops=dict(arrowstyle="-|>", color=TRAJ, lw=2.4, mutation_scale=18), zorder=3)
    # defenders at the moment of closest interaction (phase 3)
    f3 = g.closest_defender_frame if np.isfinite(g.closest_defender_frame) else g.scoring_frame
    snap = o_eng.iloc[(o_eng.frame - f3).abs().argsort()] if len(o_eng) else o_eng
    snap = snap.groupby("track_id").head(1)
    snap = snap[(snap.frame - f3).abs() <= 3]
    ax.scatter(snap.sx, snap.sy, s=380, color=DEFENDER, edgecolors="none", zorder=4)
    _ring_patch(ax, rr.cx, rr.cy, rr.major if np.isfinite(rr.major) else rd, rr.minor, lw=5)
    ax.text(rr.cx, rr.cy - 0.75 * rd, "Goal", color=RING, ha="center", fontsize=11, fontweight="bold")
    for k, (x, y) in pts.items():
        ax.scatter([x], [y], s=17 ** 2, c="#3987e5", edgecolors="white", linewidths=2, zorder=6)
        ax.text(x, y, k, ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Attacking sequence (side view, schematic)", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=10, mfc="#3987e5", mec="white", label="Striker phases 1-4"),
               plt.Line2D([], [], marker="o", ls="", ms=10, mfc=DEFENDER, mec="none", label="Defenders (at 3)"),
               plt.Line2D([], [], color=TRAJ, lw=2.4, ls=(0, (4, 3)), label="Trajectory")]
    ax.legend(handles=handles, loc="lower left", ncol=3, fontsize=9, labelcolor="white",
              borderaxespad=1.0)

    # --- (c) distance to goal & nearest defender ---------------------------
    ax = fig.add_subplot(gs[1, 0])
    rt = ring_df[ring_df.ring == g.ring].set_index("frame")
    sd = np.hypot(s.sx - rt.loc[s.frame, "cx"].ffill().to_numpy(),
                  s.sy - rt.loc[s.frame, "cy"].ffill().to_numpy()) / ppm
    t = s.time_s - g.goal_time_s
    ax.plot(t, sd, color=STRIKER, lw=2, label="striker -> goal ring")
    if len(j):
        nd = j.groupby("frame").d.min() / ppm
        ax.plot(nd.index / fps - g.goal_time_s, nd.values, color=DEFENDER, lw=2,
                label="striker -> nearest other drone")
    ax.axhline(cfg.contact_radius_ring * cfg.ring_diameter_m, color=MUTED, lw=1, ls="--")
    ax.text(t.min(), cfg.contact_radius_ring * cfg.ring_diameter_m, " contact range", va="bottom",
            color=INK2, fontsize=8)
    for k, f in zip("1234", [g.sequence_start_frame, g.approach_start_frame,
                             g.closest_defender_frame if np.isfinite(g.closest_defender_frame) else np.nan,
                             g.scoring_frame]):
        if np.isfinite(f):
            ax.axvline(f / fps - g.goal_time_s, color=GRID, lw=1.2, zorder=0)
            ax.text(f / fps - g.goal_time_s, ax.get_ylim()[1], k, ha="center", va="bottom",
                    color=INK2, fontweight="bold")
    ax.axvline(0, color=RING, lw=2)
    ax.text(0, 0, " goal light", color=INK2, fontsize=8, va="bottom")
    ax.set_xlabel("time relative to goal (s)")
    ax.set_ylabel("distance (m, approx.)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    ax.set_title("Approach: distance to goal and to nearest defender", loc="left", pad=16)

    # --- (d) the five questions ---------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    lines = [
        ("1  Preparation", f"starts in the {g.prep_zone}, {g.prep_height}; "
                           f"{g.prep_dist_to_goal_m:.1f} m from goal"),
        ("2  Approach", f"{g.approach_direction}; {g.approach_duration_s:.1f} s, "
                        f"{g.approach_path_m:.1f} m path, straightness {g.approach_straightness:.2f}; "
                        f"mean {g.mean_speed_ms:.1f} m/s, max {g.max_speed_ms:.1f} m/s"),
        ("3  Defence", f"{g.interaction}; {g.n_defenders_engaged} drone(s) within "
                       f"{cfg.defender_radius_ring * cfg.ring_diameter_m:.1f} m during the final approach; closest "
                       + (f"{g.min_defender_dist_m:.2f} m" if np.isfinite(g.min_defender_dist_m) else "n/a")),
        ("4  Scoring", f"goal light at {g.goal_time_s:.2f} s; entry {g.entry_direction} "
                       f"at {g.entry_speed_ms:.1f} m/s; passes {g.closest_to_ring_m * 100:.0f} cm from hoop centre"),
        ("5  Outcome", "GOAL (sensor confirmed). Compare with misses in success_vs_failure.png"),
    ]
    y = 0.98
    ax.text(0, y, f"Goal {g.goal_no}  ·  t = {g.goal_time_s:.2f} s  ·  striker track {g.striker_track_ids}",
            fontsize=13, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
    y -= 0.13
    import textwrap
    for head, body in lines:
        ax.text(0, y, head, fontsize=10.5, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        wrapped = textwrap.fill(body, 58)
        ax.text(0.25, y, wrapped, fontsize=10, color=INK2, va="top", transform=ax.transAxes)
        y -= 0.07 + 0.065 * wrapped.count("\n") + 0.05
    fig.suptitle(f"Goal {g.goal_no}: goal-scoring sequence", x=0.01, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    _save(fig, out)


# ---------------------------------------------------------------------------
def all_goals_grid(goals, paths, ring_df, ref, out):
    n = len(goals)
    if n == 0:
        return
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 2.35 * rows))
    axes = np.atleast_1d(axes).ravel()
    H, W = ref.shape[:2]
    img = _ref_rgb(ref)
    for ax, g in zip(axes, goals.itertuples()):
        p = paths[(paths.goal_no == g.goal_no) & (paths.role == "striker")].sort_values("frame")
        rr = ring_df[(ring_df.ring == g.ring) & (ring_df.frame == g.goal_frame)].iloc[0]
        ax.imshow(img)
        ax.grid(False)
        ax.plot(p.sx, p.sy, color=STRIKER, lw=2)
        ax.scatter(p.sx.iloc[0], p.sy.iloc[0], s=36, color=STRIKER, edgecolors="white", zorder=4)
        _ring_patch(ax, rr.cx, rr.cy, rr.major if np.isfinite(rr.major) else 60, rr.minor, lw=2)
        ax.set_xlim(0, W)
        ax.set_ylim(H * 0.88, H * 0.28)
        ax.set_xticks([])
        ax.set_yticks([])
        short = {"encountered (contact)": "contact", "bypassed defender": "bypassed",
                 "pressured, no contact": "pressured", "unopposed / avoided": "unopposed"}
        ax.set_title(f"G{g.goal_no}  {g.goal_time_s:.1f}s · {short.get(g.interaction, g.interaction)}",
                     fontsize=10, loc="left")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Striker paths of every goal (dot = start of the attacking sequence)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, out)


def attack_origins(goals, attempts, ring_df, ref, rings, out):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.imshow(_ref_rgb(ref))
    ax.grid(False)
    for r in rings:
        _ring_patch(ax, r.cx, r.cy, r.major, lw=2.5)
        ax.text(r.cx, r.cy - 0.75 * r.major, r.name.replace("_", " "), ha="center", color=INK,
                fontsize=9, fontweight="bold", path_effects=HALO)
    for g in goals.itertuples():
        ax.annotate("", xy=(g.approach_start_x, g.approach_start_y), xytext=(g.prep_x, g.prep_y),
                    arrowprops=dict(arrowstyle="-", color=STRIKER, lw=1, alpha=0.6, ls="--"))
        ax.scatter(g.prep_x, g.prep_y, s=170, color=STRIKER, edgecolors="white", lw=1.5, zorder=5)
        ax.text(g.prep_x, g.prep_y, str(g.goal_no), color="white", fontsize=7.5, ha="center",
                va="center", fontweight="bold", zorder=6)
        ax.scatter(g.approach_start_x, g.approach_start_y, s=50, marker="D", color=STRIKER,
                   edgecolors="white", zorder=5)
    # thirds of the field (between the two rings)
    if len(rings) == 2:
        (l, r) = rings
        for u in (1 / 3, 2 / 3):
            x = l.cx + u * (r.cx - l.cx)
            ax.axvline(x, color="white", lw=1, ls=":", alpha=0.9)
        for u, lab in ((1 / 6, "defensive third"), (0.5, "midfield"), (5 / 6, "attacking third")):
            ax.text(l.cx + u * (r.cx - l.cx), 30, lab, ha="center", color=INK, fontsize=10,
                    path_effects=HALO)
    ax.set_xticks([])
    ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", ms=11, mfc=STRIKER, mec="white", label="sequence start (goal no.)"),
               plt.Line2D([], [], marker="D", ls="", ms=7, mfc=STRIKER, mec="white", label="start of final approach")]
    ax.legend(handles=handles, loc="lower left", fontsize=9, facecolor="white", framealpha=0.85, frameon=True)
    ax.set_title("1. Preparation: where do the goal-scoring attacks begin?", loc="left", fontsize=14)
    _save(fig, out)


def success_vs_failure(attempts, out):
    if attempts.empty or attempts.success.nunique() < 2:
        return
    feats = [("approach_speed_ms", "approach speed (m/s)"), ("entry_speed_ms", "entry speed (m/s)"),
             ("straightness_2s", "path straightness, last 2 s"), ("closest_to_ring_m", "closest pass to hoop centre (m)"),
             ("min_defender_dist_m", "closest other drone (m)"), ("n_defenders_near", "drones within pressure radius")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rng = np.random.default_rng(0)
    for ax, (c, lab) in zip(axes.ravel(), feats):
        for k, (ok, colr, name) in enumerate([(True, STRIKER, "goal"), (False, MISS, "miss")]):
            v = attempts.loc[attempts.success == ok, c].dropna().to_numpy(float)
            if len(v) == 0:
                continue
            ax.boxplot([v], positions=[k], widths=0.5, showfliers=False,
                       medianprops=dict(color=INK, lw=2), boxprops=dict(color=MUTED),
                       whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=64, color=colr, edgecolors="white",
                       lw=1.5, zorder=3, alpha=0.95)
            ax.text(k, ax.get_ylim()[1] if False else np.nanmax(v), f" median {np.median(v):.2f}",
                    fontsize=8, color=INK2, ha="left", va="bottom")
        ax.set_xticks([0, 1], [f"goals (n={int(attempts.success.sum())})",
                               f"misses (n={int((~attempts.success).sum())})"])
        ax.set_title(lab, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    fig.suptitle("5. Outcome: what distinguishes successful from unsuccessful attempts?", x=0.01,
                 ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, out)


def category_bars(goals, attempts, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    specs = [(goals, "prep_zone", "1. Where attacks start (goals)", STRIKER),
             (goals, "interaction", "3. Defensive interaction (goals)", STRIKER),
             (goals, "entry_direction", "4. Entry direction into the hoop (goals)", STRIKER)]
    for ax, (df, col, title, colr) in zip(axes, specs):
        if df.empty:
            continue
        vc = df[col].value_counts().sort_values()
        ax.barh(vc.index, vc.values, color=colr, height=0.6)
        for y, v in enumerate(vc.values):
            ax.text(v, y, f" {v}", va="center", color=INK, fontsize=10)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("number of goals")
        ax.set_xlim(0, vc.max() * 1.2)
    fig.tight_layout()
    _save(fig, out)


def occupancy_heatmap(trk, ref, rings, out, bins=(96, 54)):
    H, W = ref.shape[:2]
    m = trk[trk.measured]
    h, xe, ye = np.histogram2d(m.sx, m.sy, bins=bins, range=[[0, W], [0, H]])
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.imshow(_ref_rgb(ref, dim=0.4))
    ax.grid(False)
    hm = np.ma.masked_where(h.T == 0, h.T)
    im = ax.imshow(hm, extent=[0, W, H, 0], cmap="Blues", alpha=0.85, interpolation="bilinear")
    for r in rings:
        _ring_patch(ax, r.cx, r.cy, r.major, lw=2.5)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("drone detections per cell")
    ax.set_title("Where the drones fly: occupancy of all tracked drones", loc="left", fontsize=14)
    _save(fig, out)


def goals_table_png(goals, out):
    if goals.empty:
        return
    cols = [("goal_no", "Goal"), ("goal_time_s", "Time (s)"), ("prep_zone", "1 Start zone"),
            ("prep_height", "1 Start height"), ("approach_direction", "2 Approach"),
            ("approach_duration_s", "2 Dur (s)"), ("mean_speed_ms", "2 Speed (m/s)"),
            ("interaction", "3 Defence"), ("min_defender_dist_m", "3 Closest (m)"),
            ("entry_direction", "4 Entry")]
    t = goals[[c for c, _ in cols]].copy()
    for c in ("goal_time_s", "approach_duration_s", "mean_speed_ms", "min_defender_dist_m"):
        t[c] = t[c].map(lambda v: "-" if not np.isfinite(v) else f"{v:.2f}")
    fig, ax = plt.subplots(figsize=(18, 0.42 * len(t) + 1.2))
    ax.axis("off")
    tb = ax.table(cellText=t.values, colLabels=[n for _, n in cols], loc="upper left", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.45)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#efeeea")
        else:
            cell.set_text_props(color=INK)
    ax.set_title("Goal-scoring sequences: summary", loc="left", fontsize=14)
    _save(fig, out)


def make_all(out_dir, meta, rings, ring_df, events, goals, paths, attempts, trk, ref, cfg):
    out = Path(out_dir) / "plots"
    (out / "goals").mkdir(parents=True, exist_ok=True)
    fps = meta["fps"]
    goal_timeline(ring_df, events, attempts, fps, out / "01_goal_timeline.png")
    goals_table_png(goals, out / "02_goals_table.png")
    attack_origins(goals, attempts, ring_df, ref, rings, out / "03_attack_origins.png")
    category_bars(goals, attempts, out / "04_sequence_categories.png")
    success_vs_failure(attempts, out / "05_success_vs_failure.png")
    all_goals_grid(goals, paths, ring_df, ref, out / "06_all_goal_paths.png")
    occupancy_heatmap(trk, ref, rings, out / "07_drone_occupancy.png")
    for g in goals.itertuples():
        goal_figure(g, paths, ring_df, ref, fps, out / "goals" / f"goal_{g.goal_no:02d}.png", cfg)
    return out
