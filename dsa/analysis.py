"""Goal-scoring sequence analysis.

For every goal (goal light on a ring) the full attacking sequence is analysed,
following the five questions of the analysis brief:

1. Preparation          - where does the striker begin its attack?
2. Approach             - which direction / trajectory does it follow?
3. Defensive interaction- does it avoid, bypass or encounter defenders?
4. Scoring attempt      - does it pass through the goal?
5. Outcome              - what distinguishes successful and unsuccessful attempts?

Coordinates are in the stabilised reference image (px at processing scale).
A metric scale is derived from the goal ring (official diameter 0.40 m); it is
exact only at the depth of the goal, so speeds / distances are approximate.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


# ----------------------------------------------------------------------------
# preparation of track data
# ----------------------------------------------------------------------------
def smooth_tracks(trk, fps):
    """Add smoothed positions and velocities (px/s) per track."""
    out = []
    for tid, d in trk.groupby("track_id"):
        d = d.sort_values("frame").copy()
        n = len(d)
        if n >= 7:
            win = min(9, n if n % 2 else n - 1)
            d["sx"] = savgol_filter(d.x, win, 2)
            d["sy"] = savgol_filter(d.y, win, 2)
        else:
            d["sx"], d["sy"] = d.x, d.y
        d["vx"] = np.gradient(d.sx.to_numpy(float)) * fps
        d["vy"] = np.gradient(d.sy.to_numpy(float)) * fps
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else trk


def assign_teams(trk, mode="none"):
    """Estimate team from LED colour signature (k-means, k=2, on red+green share).

    Drones of one team show almost only blue LEDs, the other team shows
    red/green LEDs.  Result: per-track table with 'team' and colour shares.
    """
    m = trk[trk.measured]
    col = m.groupby("track_id")[["r", "g", "b"]].mean()
    col["warm"] = col.r + col.g                     # share of non-blue LED light
    w = col.warm.to_numpy()
    c1, c2 = np.percentile(w, 20), np.percentile(w, 90)
    for _ in range(50):                             # 1-D two-means
        lab = np.abs(w - c1) > np.abs(w - c2)
        n1, n2 = w[~lab], w[lab]
        c1n, c2n = (n1.mean() if len(n1) else c1), (n2.mean() if len(n2) else c2)
        if abs(c1n - c1) < 1e-6 and abs(c2n - c2) < 1e-6:
            break
        c1, c2 = c1n, c2n
    thr = (c1 + c2) / 2
    if mode != "colour":
        # all drones carry the same blue LED band + red/green navigation
        # lights, so colour does not reveal the team: keep teams unknown
        col["team"] = "unknown"
        col["team_threshold"] = np.nan
        col["team_conf"] = np.nan
        return col.reset_index()
    col["team"] = np.where(col.warm > thr, "Red/Green LED", "Blue LED")
    col["team_threshold"] = thr
    # confidence: distance from the threshold relative to cluster gap
    col["team_conf"] = np.clip(np.abs(col.warm - thr) / max((c2 - c1) / 2, 1e-6), 0, 1)
    return col.reset_index()


def ring_track(ring_df, name, n_frames, fallback):
    """Per-frame ring centre (interpolated where not measured)."""
    d = ring_df[ring_df.ring == name].set_index("frame").reindex(range(n_frames))
    for c in ("cx", "cy", "major"):
        d[c] = d[c].interpolate(limit_direction="both")
    d["cx"] = d.cx.fillna(fallback.cx)
    d["cy"] = d.cy.fillna(fallback.cy)
    d["major"] = d.major.fillna(fallback.major)
    return d


def px_per_metre(ring_df, ring, cfg):
    """Ring diameter in px (vertical extent of the hoop stays the true 40 cm)."""
    d = ring_df[(ring_df.ring == ring.name) & ring_df.major.notna()]
    diam = np.percentile(d.major, 75) if len(d) else ring.major
    return diam / cfg.ring_diameter_m, diam


# ----------------------------------------------------------------------------
# striker path reconstruction
# ----------------------------------------------------------------------------
def _track_segment(tr, tid, f0, f1):
    d = tr[(tr.track_id == tid) & (tr.frame >= f0) & (tr.frame <= f1)]
    return d.sort_values("frame")


def stitch_backwards(tr, tid, f_start, f_end, cfg, fps, exclude_ids=()):
    """Follow a track back in time, linking fragments broken by occlusion."""
    seg = _track_segment(tr, tid, f_start, f_end)
    pieces, ids = [seg], [tid]
    first = tr[tr.track_id == tid].frame.min()
    head = tr[(tr.track_id == tid) & (tr.frame == first)].iloc[0]
    colour = tr[(tr.track_id == tid) & tr.measured][["r", "g", "b"]].mean().to_numpy()
    while first > f_start:
        ends = tr[tr.measured].groupby("track_id").agg(fe=("frame", "max"))
        cand = ends[(ends.fe < first) & (ends.fe >= first - cfg.max_missed * 2)].index
        best, best_cost = None, np.inf
        for c in cand:
            if c in ids or c in exclude_ids:
                continue
            last = tr[(tr.track_id == c) & tr.measured].sort_values("frame").iloc[-1]
            gap = first - last.frame
            dist = np.hypot(last.x - head.x, last.y - head.y)
            if dist > 40 + gap * cfg.max_match_dist * 0.5:
                continue
            ccol = tr[(tr.track_id == c) & tr.measured][["r", "g", "b"]].mean().to_numpy()
            cost = dist + 2 * gap + 150 * np.abs(ccol - colour).sum()
            if cost < best_cost:
                best, best_cost = c, cost
        if best is None:
            break
        seg = _track_segment(tr, best, f_start, first - 1)
        if seg.empty:
            break
        pieces.insert(0, seg)
        ids.insert(0, best)
        first = tr[tr.track_id == best].frame.min()
        head = tr[(tr.track_id == best) & (tr.frame == first)].iloc[0]
    path = pd.concat(pieces).drop_duplicates("frame").sort_values("frame")
    return path, ids


# ----------------------------------------------------------------------------
# descriptive helpers
# ----------------------------------------------------------------------------
def _zone(u):
    if u < 1 / 3:
        return "defensive third"
    if u < 2 / 3:
        return "midfield"
    return "attacking third"


def _height_band(dy_ring):
    # dy in ring diameters, positive = below the ring (image y grows down)
    if dy_ring < -0.75:
        return "above goal"
    if dy_ring > 0.75:
        return "below goal"
    return "goal level"


def _direction(dx, dy):
    ang = np.degrees(np.arctan2(-dy, dx))          # 0 = towards image right, 90 = up
    labels = ["from left (rightwards)", "rising, rightwards", "rising", "rising, leftwards",
              "from right (leftwards)", "dropping, leftwards", "dropping", "dropping, rightwards"]
    return ang, labels[int(((ang + 22.5) % 360) // 45)]


def sequence_features(path, ring_rt, others, team_of, striker_team, ppm, ring_diam, field,
                      fps, cfg, goal_frame):
    """Compute the five-stage description for one attacking sequence."""
    p = path.copy()
    p["rx"] = ring_rt.loc[p.frame, "cx"].to_numpy()
    p["ry"] = ring_rt.loc[p.frame, "cy"].to_numpy()
    p["dist_goal"] = np.hypot(p.sx - p.rx, p.sy - p.ry)
    pts = p[["sx", "sy"]].to_numpy()
    step = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)

    # --- 4. scoring point: closest approach to the ring around the goal ----
    near = p[(p.frame <= goal_frame + int(0.3 * fps))
             & (p.frame >= goal_frame - int(cfg.striker_search_s * fps))]
    k_goal = near.dist_goal.idxmin() if len(near) else p.index[-1]
    goal_pt = p.loc[k_goal]

    # --- 2. approach start: earliest frame from which the distance to goal
    #        keeps (almost) decreasing until the scoring point --------------
    pre = p.loc[:k_goal]
    d = pre.dist_goal.to_numpy()
    tol = 0.35 * ring_diam
    k = len(d) - 1
    running_max = d[-1]
    while k > 0:
        if d[k - 1] < running_max - tol:
            break
        running_max = max(running_max, d[k - 1])
        k -= 1
    approach = pre.iloc[k:]
    a0 = approach.iloc[0]

    # --- 1. preparation: where the sequence starts --------------------------
    s0 = p.iloc[0]
    u0 = field.u(s0.sx, s0.sy)

    # approach geometry
    ap = approach[["sx", "sy"]].to_numpy()
    ap_len = np.hypot(*np.diff(ap, axis=0).T).sum() if len(ap) > 1 else 0.0
    ap_disp = np.hypot(*(ap[-1] - ap[0])) if len(ap) > 1 else 0.0
    straightness = ap_disp / ap_len if ap_len > 0 else np.nan
    ap_dur = (approach.frame.iloc[-1] - approach.frame.iloc[0]) / fps
    speed = np.hypot(approach.vx, approach.vy)
    entry = p[(p.frame <= goal_pt.frame) & (p.frame > goal_pt.frame - int(0.35 * fps))]
    evx, evy = (entry.vx.mean(), entry.vy.mean()) if len(entry) else (np.nan, np.nan)
    ev_ang, ev_lab = _direction(evx, evy)
    ad_ang, ad_lab = _direction(ap[-1][0] - ap[0][0], ap[-1][1] - ap[0][1]) if len(ap) > 1 else (np.nan, "n/a")
    # path curvature: total absolute heading change along the approach
    if len(ap) > 3:
        hd = np.unwrap(np.arctan2(np.diff(ap[:, 1]), np.diff(ap[:, 0])))
        turning = float(np.degrees(np.abs(np.diff(hd)).sum()))
    else:
        turning = np.nan

    # --- 3. defensive interaction -----------------------------------------
    if striker_team in (None, "unknown"):
        opp, mates = others, others.iloc[0:0]
    else:
        opp = others[others.team != striker_team]
        mates = others[others.team == striker_team]
    window = approach.set_index("frame")[["sx", "sy", "rx", "ry"]]
    joined = opp.join(window, on="frame", how="inner", rsuffix="_s")
    pressure_px = cfg.defender_radius_ring * ring_diam
    contact_px = cfg.contact_radius_ring * ring_diam
    res = dict(n_defenders_engaged=0, min_defender_dist_m=np.nan, contact_frames=0,
               defender_between_frames=0, interaction="unopposed / avoided",
               closest_defender_frame=np.nan, closest_defender_id=np.nan)
    if len(joined):
        joined["dist"] = np.hypot(joined.sx - joined.sx_s, joined.sy - joined.sy_s)
        joined["opp_goal"] = np.hypot(joined.sx - joined.rx, joined.sy - joined.ry)
        joined["str_goal"] = np.hypot(joined.sx_s - joined.rx, joined.sy_s - joined.ry)
        close = joined[joined.dist < pressure_px]
        # "between": defender closer to the goal than the striker and inside
        # a corridor around the striker->goal line
        vx_, vy_ = joined.rx - joined.sx_s, joined.ry - joined.sy_s
        L = np.hypot(vx_, vy_).replace(0, np.nan)
        lateral = np.abs((joined.sx - joined.sx_s) * vy_ - (joined.sy - joined.sy_s) * vx_) / L
        between = joined[(joined.opp_goal < joined.str_goal) & (lateral < 1.5 * ring_diam)
                         & (joined.dist < pressure_px)]
        kmin = joined.dist.idxmin()
        res.update(n_defenders_engaged=int(close.track_id.nunique()),
                   min_defender_dist_m=float(joined.dist.min() / ppm),
                   contact_frames=int((joined.dist < contact_px).sum()),
                   defender_between_frames=int(len(between)),
                   closest_defender_frame=int(joined.loc[kmin, "frame"]),
                   closest_defender_id=int(joined.loc[kmin, "track_id"]))
        if res["contact_frames"] >= 2:
            res["interaction"] = "encountered (contact)"
        elif res["defender_between_frames"] >= 3:
            res["interaction"] = "bypassed defender"
        elif len(close):
            res["interaction"] = "pressured, no contact"

    return dict(
        sequence_start_frame=int(s0.frame),
        approach_start_frame=int(a0.frame),
        scoring_frame=int(goal_pt.frame),
        # 1. preparation
        prep_x=float(s0.sx), prep_y=float(s0.sy),
        prep_field_pos=float(u0), prep_zone=_zone(u0),
        prep_height=_height_band((s0.sy - s0.ry) / ring_diam),
        prep_dist_to_goal_m=float(s0.dist_goal / ppm),
        # 2. approach
        approach_start_x=float(a0.sx), approach_start_y=float(a0.sy),
        approach_zone=_zone(field.u(a0.sx, a0.sy)),
        approach_duration_s=float(ap_dur),
        approach_path_m=float(ap_len / ppm),
        approach_straightness=float(straightness),
        approach_turning_deg=turning,
        approach_direction_deg=float(ad_ang), approach_direction=ad_lab,
        mean_speed_ms=float(speed.mean() / ppm) if len(speed) else np.nan,
        max_speed_ms=float(speed.max() / ppm) if len(speed) else np.nan,
        entry_speed_ms=float(np.hypot(evx, evy) / ppm),
        entry_angle_deg=float(ev_ang), entry_direction=ev_lab,
        total_path_m=float(step.sum() / ppm),
        # 3. defence
        **res,
        n_teammates_in_window=int(mates.track_id.nunique()),
        n_other_drones_in_window=int(others.track_id.nunique()),
        # 4. scoring attempt
        closest_to_ring_m=float(goal_pt.dist_goal / ppm),
    )


class Field:
    """Field-length coordinate u: 0 at the left goal ring, 1 at the right."""

    def __init__(self, left, right):
        self.p0 = np.array([left.cx, left.cy])
        self.p1 = np.array([right.cx, right.cy])
        self.v = self.p1 - self.p0
        self.L2 = float(self.v @ self.v)

    def u(self, x, y):
        return float(((np.array([x, y]) - self.p0) @ self.v) / self.L2)


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------
def analyse_match(meta, rings, ring_df, trk, goals, cfg):
    fps = meta["fps"]
    n = meta["n_frames"]
    trk = smooth_tracks(trk, fps)
    teams = assign_teams(trk, cfg.team_mode)
    trk = trk.merge(teams[["track_id", "team"]], on="track_id", how="left")
    by_name = {r.name: r for r in rings}
    left = by_name.get("left_goal", rings[0])
    right = by_name.get("right_goal", rings[-1])
    field = Field(left, right)

    goal_rows, paths, attempts = [], [], []
    for ring in rings:
        rg = goals[goals.ring == ring.name] if len(goals) else goals
        rt = ring_track(ring_df, ring.name, n, ring)
        ppm, ring_diam = px_per_metre(ring_df, ring, cfg)
        # attacking direction: towards this ring
        prev_goal_frame = -10 ** 9
        for gi, g in enumerate(rg.itertuples(), start=1):
            gf = g.onset_frame
            seq_floor = prev_goal_frame + int(0.5 * fps)   # a new attack starts after the last goal
            prev_goal_frame = gf
            f0 = gf - int(cfg.striker_search_s * fps)
            cand = trk[(trk.frame >= f0) & (trk.frame <= gf + int(0.2 * fps)) & trk.measured].copy()
            if cand.empty:
                continue
            cand["dg"] = np.hypot(cand.sx - rt.loc[cand.frame, "cx"].to_numpy(),
                                  cand.sy - rt.loc[cand.frame, "cy"].to_numpy())
            # striker = the drone that comes closest to the ring centre just
            # before the light turns red (ties -> later in time)
            best = cand.sort_values(["dg", "frame"], ascending=[True, False]).iloc[0]
            tid = int(best.track_id)
            seq_start = max(0, gf - int(cfg.pre_goal_window_s * fps), seq_floor)
            seq_end = min(n - 1, gf + int(cfg.post_goal_window_s * fps))
            path, ids = stitch_backwards(trk, tid, seq_start, seq_end, cfg, fps)
            path = path[path.frame <= seq_end]
            striker_team = teams.set_index("track_id").team.get(tid)
            others = trk[(~trk.track_id.isin(ids)) & (trk.frame >= path.frame.min())
                         & (trk.frame <= seq_end)]
            feats = sequence_features(path, rt, others, None, striker_team, ppm, ring_diam,
                                      field, fps, cfg, gf)
            goal_rows.append(dict(goal_no=len(goal_rows) + 1, ring=ring.name, goal_frame=gf,
                                  goal_time_s=gf / fps, striker_track_ids="+".join(map(str, ids)),
                                  striker_team_est=striker_team,
                                  striker_min_dist_to_ring_px=float(best.dg),
                                  striker_confidence="high" if best.dg <= cfg.striker_max_dist_ring * ring_diam
                                  else "low (track lost near ring)",
                                  **feats))
            pp = path[["frame", "time_s", "track_id", "sx", "sy", "vx", "vy"]].copy()
            pp["goal_no"] = len(goal_rows)
            pp["role"] = "striker"
            oo = others[["frame", "time_s", "track_id", "sx", "sy", "vx", "vy", "team"]].copy()
            oo["goal_no"] = len(goal_rows)
            oo["role"] = np.where((oo.team == striker_team) & (striker_team != "unknown"),
                                  "teammate", "defender")
            paths.append(pd.concat([pp, oo.drop(columns="team")], ignore_index=True))

        # --- all scoring attempts (successful or not) on this ring ------------
        if len(rg) == 0:
            continue
        attempts += find_attempts(trk, rt, rg, ring, ppm, ring_diam, teams, field, fps, cfg,
                                  [r for r in goal_rows if r["ring"] == ring.name])

    goals_tbl = pd.DataFrame(goal_rows)
    paths_tbl = pd.concat(paths, ignore_index=True) if paths else pd.DataFrame()
    att_tbl = pd.DataFrame(attempts)
    if len(att_tbl):
        att_tbl = att_tbl.sort_values("attempt_frame").reset_index(drop=True)
        att_tbl.insert(0, "attempt_no", range(1, len(att_tbl) + 1))
    return goals_tbl, paths_tbl, att_tbl, teams, trk


def _attempt_features(m, tid, frame, ring_diam, ppm, team_of, field, fps, cfg):
    """Features of one scoring attempt by track `tid` peaking at `frame`."""
    tr = m[m.track_id == tid]
    seg = tr[(tr.frame >= frame - int(2.0 * fps)) & (tr.frame <= frame + int(0.3 * fps))]
    prev = tr[(tr.frame < frame) & (tr.frame >= frame - int(0.5 * fps))]
    if len(seg) < 3:
        return None
    st = team_of.get(tid)
    others = m[(m.track_id != tid) & (m.frame >= frame - int(2.0 * fps)) & (m.frame <= frame)]
    opp = others if st in (None, "unknown") else others[others.team != st]
    j = opp.join(seg.set_index("frame")[["sx", "sy"]], on="frame", how="inner", rsuffix="_s")
    md = np.hypot(j.sx - j.sx_s, j.sy - j.sy_s).min() / ppm if len(j) else np.nan
    at = tr[tr.frame == frame]
    ax, ay = (at.sx.iloc[0], at.sy.iloc[0]) if len(at) else (seg.sx.iloc[-1], seg.sy.iloc[-1])
    sp = np.hypot(seg.vx, seg.vy)
    pts = seg[["sx", "sy"]].to_numpy()
    plen = np.hypot(*np.diff(pts, axis=0).T).sum()
    disp = np.hypot(*(pts[-1] - pts[0]))
    e = prev.iloc[-5:] if len(prev) else seg.iloc[-5:]
    ang, lab = _direction(e.vx.mean(), e.vy.mean())
    near = opp[(opp.frame == frame)
               & (np.hypot(opp.sx - ax, opp.sy - ay) < cfg.defender_radius_ring * ring_diam)]
    return dict(track_id=int(tid), team_est=st,
                closest_to_ring_m=float(seg.dg.min() / ppm),
                approach_speed_ms=float(sp.mean() / ppm),
                entry_speed_ms=float(np.hypot(e.vx.mean(), e.vy.mean()) / ppm),
                entry_angle_deg=float(ang), entry_direction=lab,
                straightness_2s=float(disp / plen) if plen > 0 else np.nan,
                start_zone=_zone(field.u(pts[0][0], pts[0][1])),
                start_height=_height_band((pts[0][1] - seg.ry.iloc[0]) / ring_diam),
                min_defender_dist_m=float(md),
                n_defenders_near=int(near.track_id.nunique()))


def find_attempts(trk, rt, rg, ring, ppm, ring_diam, teams, field, fps, cfg, goal_rows):
    """All scoring attempts on one ring.

    Successful attempts are the goals (sensor light).  Unsuccessful attempts:
    a drone enters the goal zone (attempt_radius_ring) while closing in on the
    ring, outside any goal sequence, and no goal light follows.
    """
    rad = cfg.attempt_radius_ring * ring_diam
    team_of = teams.set_index("track_id").team
    m = trk[trk.measured].copy()
    m["rx"] = rt.loc[m.frame, "cx"].to_numpy()
    m["ry"] = rt.loc[m.frame, "cy"].to_numpy()
    m["dg"] = np.hypot(m.sx - m.rx, m.sy - m.ry)
    m["vr"] = ((m.sx - m.rx) * m.vx + (m.sy - m.ry) * m.vy) / m.dg.replace(0, np.nan)

    # frames belonging to a goal sequence (approach + light) are not "misses"
    blocked = np.zeros(int(m.frame.max()) + 2, bool)
    for g in rg.itertuples():
        blocked[max(0, g.onset_frame - int(1.5 * fps)):g.end_frame + 1] = True

    rows = []
    for g in goal_rows:
        tid = int(g["striker_track_ids"].split("+")[-1])
        f = feats = None
        sub = m[(m.track_id == tid) & (m.frame <= g["goal_frame"] + int(0.3 * fps))
                & (m.frame >= g["goal_frame"] - int(cfg.striker_search_s * fps))]
        if len(sub):
            f = int(sub.loc[sub.dg.idxmin(), "frame"])
            feats = _attempt_features(m, tid, f, ring_diam, ppm, team_of, field, fps, cfg)
        row = dict(ring=ring.name, attempt_frame=f if f is not None else g["goal_frame"],
                   success=True, goal_no=g["goal_no"])
        row.update(feats or dict(track_id=tid))
        rows.append(row)

    last_by_track = {}
    for r in m[m.dg < rad].sort_values("frame").itertuples():
        if blocked[r.frame]:
            continue
        last = last_by_track.get(r.track_id, -10 ** 9)
        last_by_track[r.track_id] = r.frame
        if r.frame - last < cfg.attempt_cooldown_s * fps:
            continue
        prev = m[(m.track_id == r.track_id) & (m.frame < r.frame) & (m.frame >= r.frame - int(0.5 * fps))]
        if len(prev) < 3 or prev.vr.mean() > -0.5 * ring_diam:      # not closing in
            continue
        # take the closest point of this pass as the attempt moment
        pas = m[(m.track_id == r.track_id) & (m.frame >= r.frame) & (m.frame <= r.frame + int(0.6 * fps))]
        f = int(pas.loc[pas.dg.idxmin(), "frame"]) if len(pas) else int(r.frame)
        feats = _attempt_features(m, r.track_id, f, ring_diam, ppm, team_of, field, fps, cfg)
        if feats is None:
            continue
        row = dict(ring=ring.name, attempt_frame=f, success=False, goal_no=np.nan)
        row.update(feats)
        rows.append(row)
    for row in rows:
        row["attempt_time_s"] = row["attempt_frame"] / fps
    return rows
