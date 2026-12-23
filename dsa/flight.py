"""Flight-trajectory analysis for the three research objectives.

RO1  Extract and reconstruct drone flight trajectories
     - link broken tracker fragments into continuous flights (global
       end->start assignment: predicted position, time gap, LED colour)
     - fill short gaps, smooth (Savitzky-Golay) and convert to metric
       field coordinates with a perspective-corrected scale
     - per-frame kinematics: velocity, acceleration, jerk, heading,
       turn rate, curvature

RO2  Quantify flight performance from trajectory-derived metrics
     - per-flight speed / acceleration / jerk statistics, path efficiency,
       turning, altitude control, hover stability, smoothness (SPARC, LDJ),
       positional jitter, and two composite indices (agility, control)

RO3  Identify movement patterns and variation in control performance
     - per-frame movement primitives (hover, cruise, sprint, climb, descend,
       turn) -> segments, time budget and primitive transition matrix
     - unsupervised clustering of 1.5 s flight windows into movement patterns
     - variation of control performance between flights, over match time,
       and for goal-scoring vs. other flights

Metric coordinates (single side-view camera)
--------------------------------------------
The two goal rings (40 cm) give the pixel scale at both ends of the field.
The scale s(u) [px/m] is interpolated linearly along the field axis u
(0 = left ring, 1 = right ring), a first-order perspective correction.
    X  along-field distance from the left ring  = integral of L_px / s(u) du
    Z  height relative to the line joining the two ring centres
       (positive = above goal height)
Depth across the pitch is not observable; X/Z are projections onto the
plane through both rings.

Calibrated pinhole model (used when cfg.ring_separation_m is set, default 6 m)
-----------------------------------------------------------------------------
The camera films the field obliquely, so most of the ring-to-ring distance lies
in depth and the image shows only its lateral part. With a pinhole camera
(principal point = image centre, unknown focal length f [px]) a ring of
diameter D seen at s px/m lies at depth f/s. Its 3-D centre is
    P = ((u - cx)/s, (v - cy)/s, f/s)        (camera frame, y down).
The known separation |P_R - P_L| = ring_separation_m fixes f. Each drone
position is then the intersection of its viewing ray with the vertical plane
through both ring centres (the vertical is the camera's y axis made
orthogonal to the horizontal ring-to-ring axis):
    X  along-field distance from the left ring centre
    Z  height relative to the ring centres (positive = up)
"""
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

PRIMITIVES = ["hover", "cruise", "sprint", "climb", "descend", "turn"]


# =============================================================================
# geometry: pixel -> metric field coordinates
# =============================================================================
class FieldGeometry:
    def __init__(self, left, right, ppm_left, ppm_right, separation_m=None):
        self.p0 = np.array([left.cx, left.cy], float)
        self.p1 = np.array([right.cx, right.cy], float)
        v = self.p1 - self.p0
        self.L = float(np.hypot(*v))
        self.e_u = v / self.L
        self.e_n = np.array([self.e_u[1], -self.e_u[0]])      # image "up" normal
        if self.e_n[1] > 0:
            self.e_n = -self.e_n
        self.sL, self.sR = float(ppm_left), float(ppm_right)
        self.k = 1.0
        if separation_m:
            self.k = separation_m / self._X_raw(1.0)

    def s(self, u):
        s = self.sL + (self.sR - self.sL) * np.asarray(u, float)
        return np.maximum(s, 0.3 * min(self.sL, self.sR))

    def _X_raw(self, u):
        u = np.asarray(u, float)
        d = self.sR - self.sL
        if abs(d) < 1e-6:
            return u * self.L / self.sL
        return self.L / d * np.log(self.s(u) / self.sL)

    def to_metric(self, x, y):
        q = np.stack([np.asarray(x, float), np.asarray(y, float)], -1) - self.p0
        u = q @ self.e_u / self.L
        w = q @ self.e_n
        return self.k * self._X_raw(u), w / self.s(u), u

    @property
    def length_m(self):
        return float(self.k * self._X_raw(1.0))

    calibrated = False


class PinholeFieldGeometry:
    """Ray-plane reconstruction; see module docstring. f is solved from the known
    ring separation. If that is ill-conditioned (both rings at almost the same
    depth) or impossible, f_fallback is used and positions are rescaled so that
    the ring separation is still exact."""

    def __init__(self, left, right, ppm_left, ppm_right, separation_m, image_wh,
                 f_fallback=2000.0, min_scale_ratio=1.2, inset_m=1.0, width_m=4.0):
        self.x_lo, self.x_hi = -inset_m, separation_m + inset_m     # end nets
        self.half_w = width_m / 2.0                                   # rings on the centre line
        self.cx0, self.cy0 = image_wh[0] / 2.0, image_wh[1] / 2.0
        self.sL, self.sR = float(ppm_left), float(ppm_right)
        self.sep = float(separation_m)
        self.uv0 = np.array([left.cx, left.cy], float)
        self.uv1 = np.array([right.cx, right.cy], float)
        lat = np.hypot(*(self.uv1 - [self.cx0, self.cy0]) / self.sR - (self.uv0 - [self.cx0, self.cy0]) / self.sL)
        dz = abs(1 / self.sR - 1 / self.sL)
        ratio = max(self.sL, self.sR) / min(self.sL, self.sR)
        self.lateral_m = float(lat)
        if lat < self.sep and ratio >= min_scale_ratio:
            self.f = float(np.sqrt(self.sep ** 2 - lat ** 2) / dz)
            self.f_source = "solved"
        else:
            self.f = float(f_fallback)
            self.f_source = "fallback"
        self.PL, self.PR = self._ring3d(self.uv0, self.sL), self._ring3d(self.uv1, self.sR)
        self.k = self.sep / float(np.linalg.norm(self.PR - self.PL))   # 1 when solved
        e = self.PR - self.PL
        self.e = e / np.linalg.norm(e)
        g = np.array([0.0, 1.0, 0.0]) - self.e[1] * self.e              # image-down, made horizontal-orthogonal
        self.g = g / np.linalg.norm(g)
        self.n = np.cross(self.e, self.g)
        self.depth_L, self.depth_R = float(self.PL[2] * self.k), float(self.PR[2] * self.k)
        self.hfov_deg = float(np.degrees(2 * np.arctan(self.cx0 / self.f)))
        # angle between the line of sight to the field centre and the field axis
        c = (self.PL + self.PR) / 2
        self.view_angle_deg = float(np.degrees(np.arccos(abs(c @ self.e) / np.linalg.norm(c))))
        self.L = float(np.hypot(*(self.uv1 - self.uv0)))
        self.e_u = (self.uv1 - self.uv0) / self.L
        # camera position in field coordinates (X from the left ring, Y across, Z up)
        cam = -self.PL * self.k
        self.camera_xyz = (float(cam @ self.e), float(cam @ self.n), float(-(cam @ self.g)))

    def _ring3d(self, uv, s):
        return np.array([(uv[0] - self.cx0) / s, (uv[1] - self.cy0) / s, self.f / s])

    def to_metric(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        d = np.stack([(x - self.cx0) / self.f, (y - self.cy0) / self.f, np.ones_like(x)], -1)
        t = self._ray_t(d)
        P = d * t[..., None] - self.PL
        u = (np.stack([x, y], -1) - self.uv0) @ self.e_u / self.L
        return self.k * (P @ self.e), -self.k * (P @ self.g), u

    def _ray_t(self, d):
        """Ray parameter of the reconstructed point. Default: intersection with the
        centre plane (across-field offset Y = 0). Because the field is seen
        obliquely, a drone off the centre line would then be placed far beyond the
        end nets, so t is restricted to the part of the ray that lies over the
        8 x 4 m footprint (-inset <= X <= sep + inset, |Y| <= width/2) and the
        feasible point closest to the centre plane is taken."""
        de, dn = d @ self.e, d @ self.n
        pe, pn = self.PL @ self.e, self.PL @ self.n
        with np.errstate(divide="ignore", invalid="ignore"):
            t_plane = pn / dn
            # X(t) = t*de - pe in [x_lo, x_hi];  Y(t) = t*dn - pn in [-w, w]   (unscaled units)
            xl, xh = self.x_lo / self.k, self.x_hi / self.k
            w = self.half_w / self.k
            a1, b1 = (xl + pe) / de, (xh + pe) / de
            a2, b2 = (-w + pn) / dn, (w + pn) / dn
        lo = np.fmax(np.fmin(a1, b1), np.fmin(a2, b2))
        hi = np.fmin(np.fmax(a1, b1), np.fmax(a2, b2))
        lo = np.fmax(lo, 1e-3)
        t = np.where(np.isfinite(t_plane), t_plane, (lo + hi) / 2)
        feasible = lo <= hi
        t_box = np.clip(t, lo, hi)
        # ray misses the footprint (blob outside the net): keep X inside the field only
        t_x = np.clip(t, np.fmax(np.fmin(a1, b1), 1e-3), np.fmax(a1, b1))
        out = np.where(feasible, t_box, t_x)
        self.last_clamped = ~np.isclose(out, t) | ~np.isfinite(t_plane)
        # along-field uncertainty: X extent of the ray segment that lies over the footprint
        self.last_x_halfrange = np.where(feasible, 0.5 * self.k * np.abs(hi - lo) * np.abs(de), np.nan)
        return out

    def depth(self, x, y):
        """Camera distance [m] of the reconstructed point seen at pixel (x, y)."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        d = np.stack([(x - self.cx0) / self.f, (y - self.cy0) / self.f, np.ones_like(x)], -1)
        return self.k * self._ray_t(d) * np.linalg.norm(d, axis=-1)

    @property
    def length_m(self):
        return self.sep

    calibrated = True


# =============================================================================
# RO1 - trajectory reconstruction
# =============================================================================
def link_fragments(trk, fps, cfg):
    """Assign a trajectory id to every tracker fragment (global linking).

    Each fragment end may be joined to at most one later fragment start.
    Cost = distance between the constant-velocity prediction and the
    start + time-gap penalty + LED colour difference.
    """
    m = trk[trk.measured]
    frag = []
    for tid, d in m.groupby("track_id"):
        d = d.sort_values("frame")
        tail, head = d.iloc[-min(5, len(d)):], d.iloc[:min(5, len(d))]
        vend = (np.polyfit(tail.frame, tail[["x", "y"]].to_numpy(), 1)[0]
                if len(tail) >= 3 else np.zeros(2))
        frag.append(dict(tid=tid, f0=int(d.frame.iloc[0]), f1=int(d.frame.iloc[-1]),
                         x0=d.x.iloc[0], y0=d.y.iloc[0], x1=d.x.iloc[-1], y1=d.y.iloc[-1],
                         vend=vend, col=d[["r", "g", "b"]].mean().fillna(0).to_numpy()))
    n = len(frag)
    if n == 0:
        return {}
    gap_max = int(cfg.link_max_gap_s * fps)
    BIG = 1e9
    C = np.full((n, n), BIG)
    for i, a in enumerate(frag):
        for j, b in enumerate(frag):
            gap = b["f0"] - a["f1"]
            if i == j or gap < 1 or gap > gap_max:
                continue
            px = a["x1"] + a["vend"][0] * gap
            py = a["y1"] + a["vend"][1] * gap
            dist = min(np.hypot(b["x0"] - px, b["y0"] - py), np.hypot(b["x0"] - a["x1"], b["y0"] - a["y1"]))
            if dist > cfg.link_base_px + cfg.link_px_per_frame * gap:
                continue
            C[i, j] = dist + cfg.link_gap_cost * gap + cfg.link_colour_cost * np.abs(a["col"] - b["col"]).sum()
    rows, cols = linear_sum_assignment(C)
    nxt = {i: j for i, j in zip(rows, cols) if C[i, j] < BIG}
    has_prev = set(nxt.values())
    traj_of, tno = {}, 0
    for i in sorted(range(n), key=lambda k: frag[k]["f0"]):
        if i in has_prev:
            continue
        tno += 1
        k = i
        while k is not None and frag[k]["tid"] not in traj_of:
            traj_of[frag[k]["tid"]] = tno
            k = nxt.get(k)
    return traj_of


def _savgol(a, win, order, deriv=0, dt=1.0):
    n = len(a)
    if n < order + 2:
        return np.gradient(a, dt) if deriv == 1 else (np.zeros(n) if deriv else a.copy())
    w = min(win, n if n % 2 else n - 1)
    if w <= order:
        return np.gradient(a, dt) if deriv == 1 else (np.zeros(n) if deriv else a.copy())
    return savgol_filter(a, w, order, deriv=deriv, delta=dt, mode="nearest")


def reconstruct_trajectories(trk, fps, geom, cfg):
    """Continuous, smoothed, metric trajectories with full kinematics."""
    traj_of = link_fragments(trk, fps, cfg)
    m = trk[trk.measured & trk.track_id.isin(traj_of)].copy()
    m["traj_raw"] = m.track_id.map(traj_of)
    max_interp = int(cfg.max_interp_gap_s * fps)
    win = int(round(cfg.smooth_window_s * fps)) | 1
    dt = 1.0 / fps
    out, tno = [], 0
    for _, d in m.groupby("traj_raw"):
        d = d.sort_values("frame").drop_duplicates("frame")
        # split where a gap is longer than we are willing to interpolate, and where
        # consecutive measurements imply an impossible speed (identity swap / bad link)
        Xr, Zr, _ = geom.to_metric(d.x.to_numpy(), d.y.to_numpy())
        df = np.diff(d.frame.to_numpy())
        v = np.hypot(np.diff(Xr), np.diff(Zr)) * fps / np.maximum(df, 1)
        brk = np.flatnonzero((df > max_interp + 1) | (v > cfg.max_plausible_speed_ms))
        for piece in (d.iloc[a:b] for a, b in zip(np.r_[0, brk + 1], np.r_[brk + 1, len(d)])):
            if piece.frame.iloc[-1] - piece.frame.iloc[0] + 1 < cfg.min_traj_s * fps:
                continue
            tno += 1
            f = np.arange(piece.frame.iloc[0], piece.frame.iloc[-1] + 1)
            p = piece.set_index("frame").reindex(f)
            meas = p.x.notna().to_numpy()
            x = p.x.interpolate().to_numpy()
            y = p.y.interpolate().to_numpy()
            X, Z, u = geom.to_metric(x, y)
            # robust pre-filter: running median removes centroid spikes (blob merges)
            Xm = median_filter(X, cfg.median_window, mode="nearest")
            Zm = median_filter(Z, cfg.median_window, mode="nearest")
            aw = max(win, int(round(cfg.acc_window_s * fps)) | 1)
            jw = max(aw, int(round(cfg.jerk_window_s * fps)) | 1)
            Xs, Zs = _savgol(Xm, win, 2), _savgol(Zm, win, 2)
            vx, vz = _savgol(Xm, win, 2, 1, dt), _savgol(Zm, win, 2, 1, dt)
            ax_, az_ = _savgol(Xm, aw, 3, 2, dt), _savgol(Zm, aw, 3, 2, dt)
            jx, jz = _savgol(Xm, jw, 4, 3, dt), _savgol(Zm, jw, 4, 3, dt)
            sp = np.hypot(vx, vz)
            heading = np.degrees(np.arctan2(vz, vx))
            moving = sp > cfg.turn_min_speed_ms
            hd = np.unwrap(np.radians(heading))
            turn = np.degrees(np.gradient(hd, dt))
            turn[~moving] = np.nan
            curv = (vx * az_ - vz * ax_) / np.maximum(sp, 1e-6) ** 3
            curv[~moving] = np.nan
            out.append(pd.DataFrame(dict(
                traj_id=tno, frame=f, time_s=f / fps, measured=meas,
                track_id=p.track_id.ffill().bfill().astype(int).to_numpy(),
                x_px=x, y_px=y, u=u, X_raw_m=X, Z_raw_m=Z, X_m=Xs, Z_m=Zs,
                vx_ms=vx, vz_ms=vz, speed_ms=sp, ax_ms2=ax_, az_ms2=az_,
                acc_ms2=np.hypot(ax_, az_),
                tang_acc_ms2=np.gradient(sp, dt),
                jerk_ms3=np.hypot(jx, jz), heading_deg=heading, turn_rate_dps=turn,
                curvature_1pm=curv)))
    if not out:
        return pd.DataFrame()
    T = pd.concat(out, ignore_index=True)
    T["primitive"] = classify_primitives(T, cfg)
    return T


# =============================================================================
# RO2 - flight performance metrics
# =============================================================================
def sparc(speed, fs, fc=10.0, amp_th=0.05, padlevel=4):
    """Spectral arc length smoothness (Balasubramanian et al. 2015). Closer to 0 = smoother."""
    if len(speed) < 8 or np.nanmax(speed) <= 0:
        return np.nan
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    M = np.abs(np.fft.fft(speed, nfft))
    M = M / M.max()
    sel = f <= fc
    f, M = f[sel], M[sel]
    idx = np.flatnonzero(M >= amp_th)
    if len(idx) < 2:
        return np.nan
    f, M = f[idx[0]:idx[-1] + 1], M[idx[0]:idx[-1] + 1]
    df = np.diff(f) / (f[-1] - f[0])
    return float(-np.sum(np.sqrt(df ** 2 + np.diff(M) ** 2)))


def log_dimensionless_jerk(jerk, speed, fs):
    T = len(speed) / fs
    vpk = np.nanmax(speed)
    if vpk <= 0 or T <= 0:
        return np.nan
    return float(-np.log(T ** 3 / vpk ** 2 * np.nansum(jerk ** 2) / fs))


def _runs(mask):
    """(start, end) index pairs of consecutive True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def flight_metrics(T, fps, cfg, geom):
    rows = []
    for tid, d in T.groupby("traj_id"):
        sp, acc, jerk = d.speed_ms.to_numpy(), d.acc_ms2.to_numpy(), d.jerk_ms3.to_numpy()
        X, Z = d.X_m.to_numpy(), d.Z_m.to_numpy()
        dur = len(d) / fps
        steps = np.hypot(np.diff(X), np.diff(Z))
        path = steps.sum()
        disp = np.hypot(X[-1] - X[0], Z[-1] - Z[0])
        # path efficiency in 1 s windows (local straightness, less dominated by flight length)
        w = int(fps)
        eff = [np.hypot(X[i + w] - X[i], Z[i + w] - Z[i]) / max(steps[i:i + w].sum(), 1e-6)
               for i in range(0, len(X) - w, max(1, w // 2))]
        hov = sp < cfg.hover_speed_ms
        mm = d.measured.to_numpy()
        hover_rms = []
        for a, b in _runs(hov):
            k = mm[a:b]
            if (b - a) >= cfg.min_hover_s * fps and k.sum() >= 5:
                seg_x, seg_z = d.X_raw_m.to_numpy()[a:b][k], d.Z_raw_m.to_numpy()[a:b][k]
                hover_rms.append(np.sqrt(np.mean((seg_x - seg_x.mean()) ** 2 + (seg_z - seg_z.mean()) ** 2)))
        jit = np.hypot(d.X_raw_m - d.X_m, d.Z_raw_m - d.Z_m).to_numpy()[mm]
        tr = np.abs(d.turn_rate_dps.to_numpy())
        hd = d.heading_deg.to_numpy()
        vx = d.vx_ms.to_numpy()
        moving = sp > cfg.turn_min_speed_ms
        rev_x = int(np.sum(np.diff(np.sign(vx[moving & (np.abs(vx) > cfg.hover_speed_ms)])) != 0)) \
            if moving.sum() > 2 else 0
        vz = d.vz_ms.to_numpy()
        prim = d.primitive.value_counts(normalize=True)
        u = d.u.to_numpy()
        rows.append(dict(
            traj_id=tid, track_ids="+".join(map(str, pd.unique(d.track_id))),
            start_frame=int(d.frame.iloc[0]), end_frame=int(d.frame.iloc[-1]),
            start_s=float(d.time_s.iloc[0]), duration_s=dur,
            measured_share=float(mm.mean()),
            # --- distance & speed
            path_length_m=float(path), displacement_m=float(disp),
            mean_speed_ms=float(np.mean(sp)), median_speed_ms=float(np.median(sp)),
            p95_speed_ms=float(np.percentile(sp, 95)), max_speed_ms=float(np.max(sp)),
            speed_cv=float(np.std(sp) / np.mean(sp)) if np.mean(sp) > 0 else np.nan,
            # --- acceleration & jerk
            mean_acc_ms2=float(np.mean(acc)), p95_acc_ms2=float(np.percentile(acc, 95)),
            max_tang_acc_ms2=float(np.max(d.tang_acc_ms2)),
            max_tang_dec_ms2=float(-np.min(d.tang_acc_ms2)),
            rms_jerk_ms3=float(np.sqrt(np.mean(jerk ** 2))),
            # --- path shape
            path_efficiency_1s=float(np.median(eff)) if eff else np.nan,
            straightness=float(disp / path) if path > 0 else np.nan,
            mean_turn_rate_dps=float(np.nanmean(tr)) if np.isfinite(tr).any() else np.nan,
            p95_turn_rate_dps=float(np.nanpercentile(tr, 95)) if np.isfinite(tr).any() else np.nan,
            total_turning_deg=float(np.nansum(np.abs(np.diff(np.unwrap(np.radians(hd[moving]))))) * 180 / np.pi)
            if moving.sum() > 2 else 0.0,
            direction_reversals=rev_x,
            # --- altitude control
            mean_height_m=float(np.mean(Z)), height_range_m=float(np.ptp(Z)),
            height_std_m=float(np.std(Z)),
            mean_abs_vz_ms=float(np.mean(np.abs(vz))),
            max_climb_ms=float(np.max(vz)), max_descent_ms=float(-np.min(vz)),
            # --- field use
            field_coverage_m=float(np.ptp(X)),
            share_left_third=float(np.mean(u < 1 / 3)), share_mid_third=float(np.mean((u >= 1 / 3) & (u < 2 / 3))),
            share_right_third=float(np.mean(u >= 2 / 3)),
            # --- control precision
            hover_share=float(hov.mean()),
            hover_rms_cm=float(100 * np.median(hover_rms)) if hover_rms else np.nan,
            jitter_rms_cm=float(100 * np.sqrt(np.mean(jit ** 2))) if len(jit) else np.nan,
            sparc=sparc(sp, fps), ldj=log_dimensionless_jerk(jerk, sp, fps),
            **{f"share_{p}": float(prim.get(p, 0.0)) for p in PRIMITIVES},
        ))
    M = pd.DataFrame(rows)
    if len(M):
        M = add_indices(M)
    return M


def _z(s):
    s = s.astype(float)
    sd = s.std()
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0


def add_indices(M):
    """Composite indices (z-score means; within the given table).

    agility_index  : how fast and dynamic the flight is
                     (p95 speed, p95 acceleration, p95 turn rate)
    control_index  : how precise / smooth the control is
                     (SPARC, LDJ, -jitter, -hover RMS, path efficiency)
    """
    ag = pd.concat([_z(M.p95_speed_ms), _z(M.p95_acc_ms2), _z(M.p95_turn_rate_dps)], axis=1)
    ct = pd.concat([_z(M.sparc), _z(M.ldj), -_z(M.jitter_rms_cm), -_z(M.hover_rms_cm),
                    _z(M.path_efficiency_1s)], axis=1)
    M["agility_index"] = ag.mean(axis=1, skipna=True)
    M["control_index"] = ct.mean(axis=1, skipna=True)
    return M


# =============================================================================
# RO3 - movement primitives, segments, patterns, variation
# =============================================================================
def classify_primitives(T, cfg):
    sp = T.speed_ms.to_numpy()
    vz = T.vz_ms.to_numpy()
    tr = np.abs(T.turn_rate_dps.fillna(0).to_numpy())
    lab = np.full(len(T), "cruise", object)
    lab[sp >= cfg.sprint_speed_ms] = "sprint"
    lab[tr >= cfg.turn_rate_dps] = "turn"
    vert = (np.abs(vz) >= cfg.vertical_ratio * sp) & (sp >= cfg.hover_speed_ms)
    lab[vert & (vz > 0)] = "climb"
    lab[vert & (vz < 0)] = "descend"
    lab[sp < cfg.hover_speed_ms] = "hover"
    # remove 1-2 frame flickers: majority filter over 5 frames within each trajectory
    s = pd.Series(lab)
    codes = s.map({p: i for i, p in enumerate(PRIMITIVES)}).to_numpy()
    out = codes.copy()
    for _, idx in T.groupby("traj_id").indices.items():
        c = codes[idx]
        for k in range(len(c)):
            w = c[max(0, k - 2):k + 3]
            out[idx[k]] = np.bincount(w, minlength=len(PRIMITIVES)).argmax()
    return np.array(PRIMITIVES, object)[out]


def movement_segments(T, fps):
    rows = []
    for tid, d in T.groupby("traj_id"):
        p = d.primitive.to_numpy()
        cut = np.flatnonzero(p[1:] != p[:-1]) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(p)]):
            s = d.iloc[a:b]
            rows.append(dict(traj_id=tid, primitive=p[a], start_frame=int(s.frame.iloc[0]),
                             end_frame=int(s.frame.iloc[-1]), duration_s=(b - a) / fps,
                             mean_speed_ms=float(s.speed_ms.mean()), mean_vz_ms=float(s.vz_ms.mean()),
                             dX_m=float(s.X_m.iloc[-1] - s.X_m.iloc[0]),
                             dZ_m=float(s.Z_m.iloc[-1] - s.Z_m.iloc[0])))
    return pd.DataFrame(rows)


def transition_matrix(S):
    """Row-normalised primitive -> primitive transition probabilities (within flights)."""
    M = pd.DataFrame(0.0, index=PRIMITIVES, columns=PRIMITIVES)
    for _, d in S.groupby("traj_id"):
        p = d.primitive.to_numpy()
        for a, b in zip(p[:-1], p[1:]):
            M.loc[a, b] += 1
    counts = M.copy()
    M = M.div(M.sum(axis=1).replace(0, np.nan), axis=0)
    return M, counts


WINDOW_FEATURES = ["mean_speed", "speed_cv", "vertical_share", "climb_balance", "straightness",
                   "turn_per_m", "x_direction"]
FEATURE_HELP = {
    "mean_speed": "mean speed (m/s)",
    "speed_cv": "speed variability (SD/mean): steady vs stop-and-go",
    "vertical_share": "|vz| / speed: 0 horizontal, 1 vertical",
    "climb_balance": "mean vz / speed: + climbing, - descending",
    "straightness": "displacement / path length",
    "turn_per_m": "heading change per metre flown (deg/m)",
    "x_direction": "net along-field displacement / path length: + rightward, - leftward",
}


def window_features(T, fps, cfg):
    w = int(round(cfg.pattern_window_s * fps))
    hop = max(1, w // 2)
    rows = []
    for tid, d in T.groupby("traj_id"):
        for a in range(0, len(d) - w + 1, hop):
            s = d.iloc[a:a + w]
            X, Z = s.X_m.to_numpy(), s.Z_m.to_numpy()
            path = np.hypot(np.diff(X), np.diff(Z)).sum()
            sp = s.speed_ms.mean()
            hd = s.heading_deg.to_numpy()[s.speed_ms.to_numpy() > cfg.turn_min_speed_ms]
            turn = np.abs(np.diff(np.unwrap(np.radians(hd)))).sum() * 180 / np.pi if len(hd) > 2 else 0.0
            rows.append(dict(traj_id=tid, start_frame=int(s.frame.iloc[0]), end_frame=int(s.frame.iloc[-1]),
                             hover_share=float((s.primitive == "hover").mean()),
                             mean_speed=sp, speed_cv=s.speed_ms.std() / sp if sp > 0 else 0,
                             vertical_share=s.vz_ms.abs().mean() / sp if sp > 0 else 0,
                             climb_balance=s.vz_ms.mean() / sp if sp > 0 else 0,
                             straightness=np.hypot(X[-1] - X[0], Z[-1] - Z[0]) / path if path > 0 else 0,
                             turn_per_m=turn / path if path > 0.05 else 0,
                             x_direction=(X[-1] - X[0]) / path if path > 0 else 0,
                             mean_height=Z.mean()))
    return pd.DataFrame(rows)


def _silhouette(Xs, lab):
    D = np.sqrt(((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1))
    ks = np.unique(lab)
    if len(ks) < 2:
        return -1
    s = np.zeros(len(Xs))
    for i in range(len(Xs)):
        same = lab == lab[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)
        b = min(D[i, lab == k].mean() for k in ks if k != lab[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0
    return s.mean()


def _name_cluster(c, med, sd):
    z = (c - med) / sd
    parts = ["fast" if z["mean_speed"] > 0.5 else "slow" if z["mean_speed"] < -0.5 else "moderate-speed"]
    if c["climb_balance"] > 0.25:
        parts.append("climbing")
    elif c["climb_balance"] < -0.25:
        parts.append("descending")
    elif c["vertical_share"] < 0.35:
        parts.append("level")
    if z["straightness"] > 0.4 and z["turn_per_m"] < 0.4:
        parts.append("straight")
    elif z["straightness"] < -0.4 or z["turn_per_m"] > 0.6:
        parts.append("curving / manoeuvring")
    if c["x_direction"] > 0.3:
        parts.append("rightward run")
    elif c["x_direction"] < -0.3:
        parts.append("leftward run")
    elif z["speed_cv"] > 0.5:
        parts.append("stop-and-go")
    return " ".join(parts)


def movement_patterns(W, cfg, seed=0):
    """Movement patterns of 1.5 s windows.

    Windows spent mostly hovering form pattern 0 ("hover / station-keeping").
    The remaining (moving) windows are clustered by k-means on standardised,
    largely speed-normalised shape features; k is chosen by silhouette in
    [pattern_k_min, pattern_k_max].
    """
    W = W.copy()
    W["pattern"] = -1
    if len(W) < 10:
        return W, pd.DataFrame()
    hov = W.hover_share >= cfg.pattern_hover_share
    W.loc[hov, "pattern"] = 0
    mv = W[~hov]
    F = mv[WINDOW_FEATURES].to_numpy(float)
    mu, sd = np.nanmean(F, 0), np.nanstd(F, 0)
    sd[sd == 0] = 1
    Xs = np.nan_to_num((F - mu) / sd)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xs), min(len(Xs), 1500), replace=False)
    best = (-2, None, None)
    sil_k = {}
    for k in range(2, cfg.pattern_k_max + 1):
        if k >= len(Xs):
            break
        cent, lab = kmeans2(Xs, k, minit="++", seed=seed, iter=50)
        if len(np.unique(lab)) < k:
            continue
        s = _silhouette(Xs[sub], lab[sub])
        sil_k[k] = s
        if k >= cfg.pattern_k_min and s > best[0]:
            best = (s, cent, lab)
    if best[1] is None:
        return W, pd.DataFrame()
    sil, cent, lab = best
    order = np.argsort(cent[:, 0])                      # by mean speed
    remap = {old: new + 1 for new, old in enumerate(order)}
    W.loc[~hov, "pattern"] = [remap[l] for l in lab]
    med = mv[WINDOW_FEATURES].median()
    sdev = mv[WINDOW_FEATURES].std().replace(0, 1)
    P = W.groupby("pattern")[WINDOW_FEATURES].mean()
    P["n_windows"] = W.groupby("pattern").size()
    P["share"] = P.n_windows / len(W)
    P["name"] = ["hover / station-keeping" if k == 0 else _name_cluster(P.loc[k], med, sdev) for k in P.index]
    dup = P.name.duplicated(keep=False)
    P.loc[dup, "name"] = [f"{n} ({i})" for n, i in zip(P.name[dup], P.index[dup])]
    P["silhouette"] = sil
    P["silhouette_by_k"] = "; ".join(f"k={k}: {v:.3f}" for k, v in sil_k.items())
    W["pattern_name"] = W.pattern.map(P.name)
    return W, P.reset_index()


def pattern_shares_per_flight(W):
    if W.empty or "pattern_name" not in W:
        return pd.DataFrame()
    return pd.crosstab(W.traj_id, W.pattern_name, normalize="index").add_prefix("pattern_share: ")


def tag_goal_involvement(M, T, goals, attempts):
    """Mark flights that contain a goal (striker) or an unsuccessful attempt."""
    key = T.set_index(["track_id", "frame"]).traj_id
    key = key[~key.index.duplicated()]

    def lookup(tid, f):
        try:
            return int(key.loc[(int(tid), int(f))])
        except (KeyError, ValueError, TypeError):
            return None
    goal_traj, att_traj = [], []
    if len(goals):
        for g in goals.itertuples():
            tid = str(g.striker_track_ids).split("+")[-1]
            t = lookup(tid, g.scoring_frame)
            if t:
                goal_traj.append(t)
    if len(attempts):
        for a in attempts[~attempts.success].itertuples():
            t = lookup(a.track_id, a.attempt_frame)
            if t:
                att_traj.append(t)
    M["n_goals"] = M.traj_id.map(pd.Series(goal_traj).value_counts()).fillna(0).astype(int)
    M["n_missed_attempts"] = M.traj_id.map(pd.Series(att_traj).value_counts()).fillna(0).astype(int)
    M["flight_role"] = np.where(M.n_goals > 0, "goal-scoring",
                                np.where(M.n_missed_attempts > 0, "attempt, no goal", "other"))
    return M


VARIATION_METRICS = ["mean_speed_ms", "p95_speed_ms", "p95_acc_ms2", "rms_jerk_ms3", "path_efficiency_1s",
                     "mean_turn_rate_dps", "height_std_m", "hover_share", "hover_rms_cm", "jitter_rms_cm",
                     "sparc", "ldj", "agility_index", "control_index"]


def control_variation(M, fps, n_frames):
    """Between-flight variability, temporal trend, and role comparison."""
    from scipy.stats import kruskal, spearmanr
    rows = []
    q = pd.qcut(M.start_s, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop") if len(M) >= 8 else None
    for c in VARIATION_METRICS:
        v = M[c].dropna()
        if len(v) < 3:
            continue
        r = dict(metric=c, n=len(v), median=v.median(), iqr=v.quantile(.75) - v.quantile(.25),
                 cv=v.std() / abs(v.mean()) if v.mean() and not c.endswith("_index") else np.nan)
        rho, p = spearmanr(M.loc[v.index, "start_s"], v)
        r.update(trend_rho_vs_time=rho, trend_p=p)
        for role in ("goal-scoring", "attempt, no goal", "other"):
            r[f"median_{role}"] = M.loc[M.flight_role == role, c].median()
        groups = [M.loc[M.flight_role == k, c].dropna() for k in M.flight_role.unique()]
        groups = [g for g in groups if len(g) >= 3]
        r["role_kruskal_p"] = kruskal(*groups).pvalue if len(groups) >= 2 else np.nan
        if q is not None:
            for k in q.cat.categories:
                r[f"median_time_{k}"] = M.loc[q == k, c].median()
        rows.append(r)
    return pd.DataFrame(rows)


# =============================================================================
# entry point
# =============================================================================
def analyse_flights(meta, rings, ring_df, trk, goals, attempts, cfg):
    fps = meta["fps"]
    by = {r.name: r for r in rings}
    left, right = by.get("left_goal", rings[0]), by.get("right_goal", rings[-1])
    sL = ring_scale(ring_df, left, cfg)
    sR = ring_scale(ring_df, right, cfg)
    if cfg.ring_separation_m:
        geom = PinholeFieldGeometry(left, right, sL, sR, cfg.ring_separation_m,
                                    (meta["width"] * meta["scale"], meta["height"] * meta["scale"]),
                                    cfg.focal_fallback_px, inset_m=cfg.goal_inset_m,
                                    width_m=cfg.field_width_m)
    else:
        geom = FieldGeometry(left, right, sL, sR)
    T = reconstruct_trajectories(trk, fps, geom, cfg)
    if T.empty:
        return dict(geom=geom, T=T)
    M = flight_metrics(T, fps, cfg, geom)
    M = tag_goal_involvement(M, T, goals, attempts)
    S = movement_segments(T, fps)
    TM, TC = transition_matrix(S)
    W = window_features(T, fps, cfg)
    W, P = movement_patterns(W, cfg)
    shares = pattern_shares_per_flight(W)
    if len(shares):
        M = M.merge(shares, left_on="traj_id", right_index=True, how="left")
    V = control_variation(M, fps, meta["n_frames"])
    lin = trk[trk.measured]
    summary = dict(
        ellipse_separation_estimate_m=_ellipse_separation(ring_df, geom) if not geom.calibrated else np.nan,
        n_fragments=int(lin.track_id.nunique()), n_trajectories=int(T.traj_id.nunique()),
        median_flight_s=float(M.duration_s.median()), total_flight_s=float(M.duration_s.sum()),
        interpolated_share=float(1 - T.measured.mean()),
        field_length_m=geom.length_m, ppm_left=sL, ppm_right=sR,
        calibrated=bool(geom.calibrated),
        **(dict(focal_px=geom.f, focal_source=geom.f_source, hfov_deg=geom.hfov_deg,
                camera_dist_left_m=geom.depth_L, camera_dist_right_m=geom.depth_R,
                lateral_ring_sep_m=geom.lateral_m * geom.k, view_angle_deg=geom.view_angle_deg,
                camera_x_m=geom.camera_xyz[0], camera_y_m=geom.camera_xyz[1], camera_z_m=geom.camera_xyz[2],
                **_footprint_stats(trk, geom),
                **_size_check(trk, geom, cfg))
           if geom.calibrated else {}),
        pattern_k=int(P.pattern.nunique()) if len(P) else 0,
        pattern_silhouette=float(P.silhouette.iloc[0]) if len(P) else np.nan)
    return dict(geom=geom, T=T, M=M, S=S, TM=TM, TC=TC, W=W, P=P, V=V, summary=summary)


def ring_scale(ring_df, ring, cfg):
    """px per metre at a ring: 75th percentile of the hoop diameter over frames in which
    the ring is plainly white. Lit (red) frames are excluded because overlapping red
    drones and the seeded search size inflate the fitted ellipse."""
    d = ring_df[(ring_df.ring == ring.name) & ring_df.major.notna()]
    w = d[d.red_frac < 0.1]
    src = w if len(w) >= 100 else d
    diam = np.percentile(src.major, 75) if len(src) else ring.major
    return float(diam / cfg.ring_diameter_m)


def _ellipse_separation(ring_df, geom):
    """Diagnostic only: a ring hung across the field axis appears as an ellipse with
    minor/major = cos(phi), phi = angle between the line of sight and the field axis.
    Along-field distances are foreshortened by sin(phi), so the true ring separation
    is roughly field_length_m / sin(phi). Ellipse fits are noisy (swinging rings,
    manual rings give 1.0), so this value is only reported, never applied."""
    d = ring_df.dropna(subset=["minor", "major"])
    q = (d.minor / d.major)
    q = q[(q > 0.2) & (q < 0.98)]
    if len(q) < 50:
        return np.nan
    sphi = np.sqrt(1 - np.median(q) ** 2)
    return float(geom.length_m / geom.k / sphi) if sphi > 0.1 else np.nan


def _footprint_stats(trk, geom):
    t = trk[trk.measured]
    geom.to_metric(t.x.to_numpy(), t.y.to_numpy())
    return dict(share_constrained=float(np.mean(geom.last_clamped)),
                x_uncertainty_median_m=float(np.nanmedian(geom.last_x_halfrange)))


def _size_check(trk, geom, cfg):
    """Independent check of the calibration: the drone cage (cfg.drone_diameter_m)
    should appear with a pixel size proportional to f / camera distance. Returns
    the median ratio observed/predicted and its rank correlation with distance."""
    from scipy.stats import spearmanr
    d = trk[trk.measured & trk["size"].notna()]
    if len(d) < 200:
        return {}
    z = geom.depth(d.x.to_numpy(), d.y.to_numpy())
    pred = cfg.drone_diameter_m * geom.f / z
    ok = np.isfinite(pred) & (pred > 0)
    r = d["size"].to_numpy()[ok] / pred[ok]
    from scipy.stats import theilslopes
    zz, ss = np.log(z[ok]), np.log(d["size"].to_numpy()[ok])
    sub = np.random.default_rng(0).choice(len(zz), min(len(zz), 3000), replace=False)
    slope = theilslopes(ss[sub], zz[sub])[0]          # -1 if apparent size ∝ 1/distance
    return dict(size_ratio_median=float(np.median(r)), size_ratio_iqr=float(np.subtract(*np.percentile(r, [75, 25]))),
                size_depth_loglog_slope=float(slope),
                size_rho_depth=float(spearmanr(z[ok], d["size"].to_numpy()[ok]).correlation))


def save_flight(out_dir, R):
    from pathlib import Path
    import json
    d = Path(out_dir) / "data"
    if R["T"].empty:
        return
    R["T"].to_csv(d / "trajectories.csv", index=False)
    R["M"].to_csv(d / "flight_metrics.csv", index=False)
    R["S"].to_csv(d / "movement_segments.csv", index=False)
    R["TM"].to_csv(d / "primitive_transitions.csv")
    R["W"].to_csv(d / "movement_windows.csv", index=False)
    R["P"].to_csv(d / "movement_patterns.csv", index=False)
    R["V"].to_csv(d / "control_variation.csv", index=False)
    with open(d / "flight_summary.json", "w") as f:
        json.dump(R["summary"], f, indent=2, default=float)
