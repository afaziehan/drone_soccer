"""Markdown report with automatically generated findings."""
from pathlib import Path

import numpy as np


def _pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def _cmp(att, col, unit, fmt="{:.2f}"):
    g = att.loc[att.success, col].dropna()
    m = att.loc[~att.success, col].dropna()
    if len(g) == 0 or len(m) == 0:
        return None
    return (f"| {col} | {fmt.format(g.median())} {unit} | {fmt.format(m.median())} {unit} | "
            f"{fmt.format(g.median() - m.median())} {unit} |")


def write_report(out_dir, video, meta, rings, goals, attempts, cfg, flight=None):
    out = Path(out_dir)
    n = len(goals)
    L = []
    L.append(f"# Drone soccer goal-sequence analysis: `{Path(video).name}`\n")
    L.append(f"Video: {meta['n_frames']} frames at {meta['fps']:.2f} fps "
             f"({meta['n_frames'] / meta['fps']:.1f} s), {meta['width']}x{meta['height']}.  ")
    L.append(f"Camera stabilisation: median {meta['stabilisation_inliers_median']:.0f} ORB inliers per frame.\n")
    L.append("## Goal rings\n")
    L.append("| ring | centre (px, ref. frame) | diameter (px) | goals detected |")
    L.append("|---|---|---|---|")
    for r in rings:
        k = int((goals.ring == r.name).sum()) if n else 0
        L.append(f"| {r.name} | ({r.cx:.0f}, {r.cy:.0f}) | {r.major:.0f} | {k} |")
    silent = [r.name for r in rings if n == 0 or (goals.ring == r.name).sum() == 0]
    if silent:
        L.append(f"\n*{', '.join(silent)} never switched to the red goal light in this video, "
                 "so no goals were registered on it.*\n")
    if n == 0:
        L.append("\nNo goals detected.\n")
        L += flight_section(flight, cfg) if flight is not None else []
        (out / "report.md").write_text("\n".join(L))
        return
    L.append(f"\n## Headline\n")
    L.append(f"* **{n} goals** in {meta['n_frames'] / meta['fps']:.0f} s of play "
             f"(one every {meta['n_frames'] / meta['fps'] / n:.1f} s).")
    if len(attempts):
        s = int(attempts.success.sum())
        L.append(f"* **{len(attempts)} scoring attempts** detected, {s} successful "
                 f"(conversion {_pct(s, len(attempts))}).")
    zc = goals.prep_zone.value_counts()
    L.append(f"* **Preparation:** most goal sequences start in the **{zc.index[0]}** "
             f"({zc.iloc[0]}/{n}); start height: "
             + ", ".join(f"{k} {v}" for k, v in goals.prep_height.value_counts().items()) + ".")
    dc = goals.entry_direction.value_counts()
    L.append(f"* **Approach:** typical approach lasts {goals.approach_duration_s.median():.1f} s "
             f"(median) at {goals.mean_speed_ms.median():.2f} m/s; most frequent entry into the hoop: "
             f"**{dc.index[0]}** ({dc.iloc[0]}/{n}).")
    ic = goals.interaction.value_counts()
    L.append("* **Defensive interaction:** " + ", ".join(f"{k}: {v}" for k, v in ic.items()) + ".")
    L.append("* **Scoring attempt:** every goal is confirmed by the ring's sensor light; median closest "
             f"pass of the tracked striker to the hoop centre {100 * goals.closest_to_ring_m.median():.0f} cm.")

    L.append("\n## 5. Outcome: goals vs. unsuccessful attempts (medians)\n")
    L.append("| feature | goals | misses | difference |")
    L.append("|---|---|---|---|")
    for col, unit in [("approach_speed_ms", "m/s"), ("entry_speed_ms", "m/s"), ("straightness_2s", ""),
                      ("closest_to_ring_m", "m"), ("min_defender_dist_m", "m"), ("n_defenders_near", "")]:
        row = _cmp(attempts, col, unit)
        if row:
            L.append(row)
    L.append("\n## Per-goal sequences\n")
    L.append("| # | time (s) | 1 start | 2 approach | 3 defence | 4 entry | figure |")
    L.append("|---|---|---|---|---|---|---|")
    for g in goals.itertuples():
        L.append(f"| {g.goal_no} | {g.goal_time_s:.2f} | {g.prep_zone}, {g.prep_height} | "
                 f"{g.approach_direction}, {g.approach_duration_s:.1f} s | {g.interaction} | "
                 f"{g.entry_direction} | [plot](plots/goals/goal_{g.goal_no:02d}.png) |")
    L.append("\n## Figures\n")
    for f, t in [("01_goal_timeline.png", "Goal timeline"), ("02_goals_table.png", "Summary table"),
                 ("03_attack_origins.png", "Where attacks start"),
                 ("04_sequence_categories.png", "Sequence categories"),
                 ("05_success_vs_failure.png", "Goals vs misses"),
                 ("06_all_goal_paths.png", "All goal paths"), ("07_drone_occupancy.png", "Drone occupancy")]:
        L.append(f"### {t}\n![{t}](plots/{f})\n")
    L.append("## Method notes and limitations\n")
    L.append("* Positions are in the stabilised **side view** of the camera; depth (across the pitch) is "
             "not observable from a single camera, so distances between drones are projected distances "
             "and may under-estimate true separation.")
    L.append(f"* Metric scale comes from the goal hoop (official diameter {cfg.ring_diameter_m * 100:.0f} cm) "
             "and is exact only at the depth of the goal; speeds are approximate.")
    L.append("* All drones carry the same blue LED band with red/green navigation lights, so team identity "
             "cannot be read from colour reliably; every non-striker drone close to the striker is treated "
             "as a potential defender (use `--teams colour` to try LED-colour clustering).")
    L.append("* Tracks break when drones overlap or leave the frame; the striker's path is re-linked "
             "backwards in time across short gaps (position, timing and LED colour).")
    if flight is not None:
        L += flight_section(flight, cfg)
    (out / "report.md").write_text("\n".join(L) + "\n")


# =============================================================================
# research objectives (RO1-RO3)
# =============================================================================
def _f(v, fmt="{:.2f}"):
    return "-" if v is None or not np.isfinite(v) else fmt.format(v)


def flight_section(R, cfg):
    """Markdown for the three research objectives; returns a list of lines."""
    L = []
    if R is None or R["T"].empty:
        return ["\n## Research objectives\n", "No flight trajectories could be reconstructed.\n"]
    T, M, S, P, V, s = R["T"], R["M"], R["S"], R["P"], R["V"], R["summary"]
    cal = ((f"pinhole camera calibrated from the {cfg.ring_separation_m:.0f} m ring separation "
            f"(focal length {s['focal_px']:.0f} px at processing scale, {s['focal_source']}; horizontal field of "
            f"view {s['hfov_deg']:.0f}°; camera {s['camera_dist_left_m']:.1f} m from the left and "
            f"{s['camera_dist_right_m']:.1f} m from the right ring; view {s['view_angle_deg']:.0f}° off the field "
            f"axis). Positions are the intersection of each viewing ray with the vertical plane through both "
            f"rings, kept inside the {cfg.ring_separation_m + 2 * cfg.goal_inset_m:.0f} x {cfg.field_width_m:.0f} m "
            f"footprint ({100 * s['share_constrained']:.0f}% of points needed this). Along-field position "
            f"uncertainty for off-centre drones: median ±{s['x_uncertainty_median_m']:.1f} m. Size check: drone "
            f"blobs are {_f(s.get('size_ratio_median'))}× the size predicted for a 20 cm cage")
           if s["calibrated"] else
           f"**uncalibrated**: the rings are {s['field_length_m']:.2f} m apart on the perspective-corrected "
           f"image scale; the ring-ellipse estimate of the true separation is "
           f"{_f(s['ellipse_separation_estimate_m'])} m. Pass `--ring-separation <m>` once it is measured. "
           "Along-field distances and speeds scale with it")
    L.append("\n## RO1: Flight trajectory extraction and reconstruction\n")
    L.append(f"* {s['n_fragments']} tracker fragments were linked into **{s['n_trajectories']} continuous "
             f"flights** of at least {cfg.min_traj_s:.1f} s (median {s['median_flight_s']:.1f} s, "
             f"{s['total_flight_s']:.0f} s of flight in total).")
    L.append(f"* {100 * s['interpolated_share']:.0f}% of trajectory frames were interpolated over gaps of at "
             f"most {cfg.max_interp_gap_s:.1f} s (occlusion, overlapping drones). Longer gaps split a flight.")
    L.append(f"* Positions were median-filtered ({cfg.median_window} frames) and smoothed with "
             f"Savitzky-Golay ({cfg.smooth_window_s:.2f} s). Velocity, acceleration and jerk were taken as "
             "analytic derivatives of the fit.")
    L.append(f"* Metric field coordinates: X = along the field from the left ring, Z = height relative to "
             f"goal height. Scale {s['ppm_left']:.0f} px/m at the left ring and {s['ppm_right']:.0f} px/m at "
             f"the right (40 cm hoops). Geometry: {cal}.")
    L.append(f"* Per-frame kinematics: median speed {T.speed_ms.median():.2f} m/s (p95 "
             f"{T.speed_ms.quantile(.95):.2f}), median acceleration {T.acc_ms2.median():.1f} m/s², median "
             f"turn rate {T.turn_rate_dps.abs().median():.0f} °/s while moving.")
    L.append("\nData: `data/trajectories.csv` (per frame), `data/flight_metrics.csv` (per flight).\n")
    for f, t in [("08_ro1_trajectories.png", "Reconstructed trajectories"),
                 ("09_ro1_trajectory_examples.png", "Longest flights in field coordinates"),
                 ("10_ro1_kinematics.png", "Per-frame kinematics")]:
        L.append(f"![{t}](plots/{f})\n")

    L.append("\n## RO2: Flight performance from trajectory-derived metrics\n")
    L.append("| metric | median | IQR | goal-scoring flights | attempt, no goal | other flights | "
             "role difference p (Kruskal-Wallis) |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in V.iterrows():
        L.append(f"| {r['metric']} | {_f(r['median'])} | {_f(r['iqr'])} | {_f(r.get('median_goal-scoring'))} | "
                 f"{_f(r.get('median_attempt, no goal'))} | {_f(r.get('median_other'))} | "
                 f"{_f(r['role_kruskal_p'], '{:.3f}')} |")
    L.append("\nMetric definitions:")
    L.append("* **path efficiency (1 s)**: straight-line distance divided by path length in 1 s windows (1 = "
             "perfectly straight).")
    L.append("* **SPARC**: spectral arc length of the speed profile; closer to 0 is smoother. **LDJ**: log "
             "dimensionless jerk; higher is smoother.")
    L.append("* **hover drift**: RMS deviation of raw positions during hover episodes (position holding). "
             "**jitter**: RMS between raw and smoothed position (control corrections plus measurement noise).")
    L.append("* **agility index** = mean z-score of p95 speed, p95 acceleration and p95 turn rate. **control "
             "index** = mean z-score of SPARC, LDJ, −jitter, −hover drift and path efficiency. Both are "
             "z-scored within this match.")
    best = M.sort_values("control_index", ascending=False).head(3)
    L.append("\nMost precisely controlled flights: " + ", ".join(
        f"flight {r.traj_id} ({r.start_s:.0f} s, {r.flight_role})" for r in best.itertuples()) + ".\n")
    for f, t in [("11_ro2_flight_performance.png", "Flight performance by role"),
                 ("12_ro2_agility_vs_control.png", "Agility vs control")]:
        L.append(f"![{t}](plots/{f})\n")

    L.append("\n## RO3: Flight movement patterns and variation in control performance\n")
    share = T.primitive.value_counts(normalize=True)
    L.append("**Movement primitives** (per frame: hover < "
             f"{cfg.hover_speed_ms} m/s, sprint ≥ {cfg.sprint_speed_ms} m/s, climb/descend when "
             f"|vz| ≥ {cfg.vertical_ratio}·speed, turn ≥ {cfg.turn_rate_dps:.0f} °/s): "
             + ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()) + ".")
    TM = R["TM"]
    trans = TM.stack().dropna().sort_values(ascending=False)
    L.append("Most frequent transitions: " + ", ".join(f"{a}→{b} ({v:.2f})" for (a, b), v in trans.head(5).items())
             + ".\n")
    if len(P):
        L.append(f"**Movement patterns** (k-means on {cfg.pattern_window_s:.1f} s windows, k = {len(P)}, "
                 f"silhouette {P.silhouette.iloc[0]:.2f}; by k: {P.silhouette_by_k.iloc[0]}):\n")
        L.append("| pattern | share of windows | mean speed (m/s) | speed CV | vertical share | climb balance | "
                 "straightness | turn (°/m) | x-direction |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in P.itertuples():
            L.append(f"| P{r.pattern}: {r.name} | {100 * r.share:.0f}% | {r.mean_speed:.2f} | {r.speed_cv:.2f} | "
                     f"{r.vertical_share:.2f} | {r.climb_balance:+.2f} | {r.straightness:.2f} | "
                     f"{r.turn_per_m:.0f} | {r.x_direction:+.2f} |")
        L.append("\nP0 = windows spent mostly hovering. P1+ = k-means clusters of the moving windows. A silhouette "
                 "below about 0.25 means the moving patterns form a continuum rather than sharply separated "
                 "styles; read them as typical regions of that continuum.")
    L.append("\n**Variation in control performance**\n")
    sig_t = V[(V.trend_p < 0.05)]
    if len(sig_t):
        L.append("* Significant trends over match time (Spearman, p < 0.05): " + ", ".join(
            f"{r.metric} (ρ = {r.trend_rho_vs_time:+.2f})" for r in sig_t.itertuples()) + ".")
    else:
        L.append("* No metric shows a significant trend over match time.")
    sig_r = V[(V.role_kruskal_p < 0.05)]
    if len(sig_r):
        L.append("* Metrics that differ between goal-scoring, attempt and other flights (Kruskal-Wallis, "
                 "p < 0.05): " + ", ".join(sig_r.metric) + ".")
    v = V.dropna(subset=["cv"]).sort_values("cv")
    if len(v):
        L.append(f"* Most consistent metric between flights: {v.metric.iloc[0]} (CV {v.cv.iloc[0]:.2f}). Most "
                 f"variable: {v.metric.iloc[-1]} (CV {v.cv.iloc[-1]:.2f}).")
    L.append("* p-values are uncorrected for multiple comparisons; treat them as exploratory.")
    L.append("\nData: `data/movement_segments.csv`, `data/primitive_transitions.csv`, "
             "`data/movement_windows.csv`, `data/movement_patterns.csv`, `data/control_variation.csv`. "
             "Compare matches with `python tools/compare_matches.py`.\n")
    for f, t in [("13_ro3_movement_primitives.png", "Movement primitives"),
                 ("14_ro3_movement_patterns.png", "Movement patterns"),
                 ("15_ro3_control_variation.png", "Control variation")]:
        L.append(f"![{t}](plots/{f})\n")
    L.append("*Trajectory limitations: single side-view camera, so depth across the pitch is not observed and "
             "X/Z are projections onto the plane through both rings. Identity can swap when drones cross, and "
             "linking can join two drones' fragments in crowded moments. Pilot/drone identity across flights "
             "is unknown, so variation is between flights, not between pilots.*\n")
    return L
