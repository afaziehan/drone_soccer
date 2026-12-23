#!/usr/bin/env python
"""Generate every number, table and figure the manuscript uses from results_ro/.

    python paper/make_numbers.py [results_ro]

Writes paper/tables/numbers.tex (macros), paper/tables/tab_*.tex and
copies figures to paper/figures/. Re-run after any pipeline change; nothing in
main.tex is typed in by hand.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
GEN = PAPER / "tables"
FIG = PAPER / "figures"
VERIFIED = {f"match_{m}" for m in range(31, 41)}   # goal lists checked frame by frame
import sys
sys.path.insert(0, str(ROOT))
from dsa.config import Config  # noqa: E402
cfg = Config()
EXAMPLE = "match_33"                               # match used for the single-match figures

LABEL = {
    "mean_speed_ms": r"Mean speed (m\,s$^{-1}$)", "p95_speed_ms": r"Peak speed, P95 (m\,s$^{-1}$)",
    "p95_acc_ms2": r"Peak acceleration, P95 (m\,s$^{-2}$)", "rms_jerk_ms3": r"RMS jerk (m\,s$^{-3}$)",
    "path_efficiency_1s": "Path efficiency (1 s)", "mean_turn_rate_dps": r"Mean turn rate ($^\circ$\,s$^{-1}$)",
    "height_std_m": "Height SD (m)", "hover_share": "Hover share", "hover_rms_cm": "Hover drift RMS (cm)",
    "jitter_rms_cm": "Positional jitter (cm)", "sparc": "SPARC", "ldj": "LDJ",
    "agility_index": "Agility index", "control_index": "Control index",
}


def fmt(v, d=2):
    if v is None or not np.isfinite(v):
        return "--"
    t = f"{abs(v):.{d}f}"
    return f"$-${t}" if v < 0 and float(t) != 0 else t


def pfmt(p):
    if not np.isfinite(p):
        return "--"
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def main(root="results_ro"):
    root = ROOT / root
    cm = root / "cross_match"
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(cm / "flight_metrics_all.csv")
    S = pd.read_csv(cm / "match_summary.csv", index_col=0)
    D = pd.read_csv(cm / "match_differences.csv")
    P = pd.read_csv(cm / "movement_patterns_pooled.csv")
    matches = list(S.index)
    summ = {m: json.loads((root / m / "data" / "flight_summary.json").read_text()) for m in matches}
    durations = {m: json.loads((root / m / "data" / "video_meta.json").read_text()) for m in matches}
    video_s = sum(v["n_frames"] / v["fps"] for v in durations.values())

    mac = []
    A = mac.append
    A(macro("NMatches", len(matches)))
    A(macro("NVerified", len(VERIFIED & set(matches))))
    A(macro("VideoMin", fmt(video_s / 60, 0)))
    A(macro("NFragments", sum(s["n_fragments"] for s in summ.values())))
    A(macro("NFlights", len(M)))
    A(macro("FlightMin", fmt(M.duration_s.sum() / 60, 0)))
    A(macro("MedFlightS", fmt(M.duration_s.median(), 1)))
    A(macro("IQRFlightS", f"{M.duration_s.quantile(.25):.1f}--{M.duration_s.quantile(.75):.1f}"))
    w = S.total_flight_s / S.total_flight_s.sum()
    A(macro("InterpPct", fmt(100 * (S.interpolated_share * w).sum(), 0)))
    # ---- camera calibration (pinhole model fixed by the 6 m ring separation)
    C = pd.DataFrame(summ).T
    num = lambda c: pd.to_numeric(C[c], errors="coerce")
    iqr = lambda v, d=0: f"{fmt(v.quantile(.25), d)}--{fmt(v.quantile(.75), d)}"
    A(macro("RingSep", fmt(float(cfg.ring_separation_m), 0)))
    A(macro("FieldLen", fmt(cfg.ring_separation_m + 2 * cfg.goal_inset_m, 0)))
    A(macro("FieldWidth", fmt(cfg.field_width_m, 0)))
    A(macro("NFocalSolved", int((C.focal_source == "solved").sum())))
    A(macro("FocalMed", fmt(num("focal_px").median() * 2, 0)))          # full-resolution px
    A(macro("FocalIQR", iqr(num("focal_px") * 2)))
    A(macro("HFOVMed", fmt(num("hfov_deg").median(), 0))); A(macro("HFOVIQR", iqr(num("hfov_deg"))))
    A(macro("CamNearMed", fmt(num("camera_dist_left_m").median(), 1)))
    A(macro("CamFarMed", fmt(num("camera_dist_right_m").median(), 1)))
    A(macro("ViewAngleMed", fmt(num("view_angle_deg").median(), 0))); A(macro("ViewAngleIQR", iqr(num("view_angle_deg"))))
    A(macro("LateralSepMed", fmt(num("lateral_ring_sep_m").median(), 1)))
    A(macro("ConstrainedPct", fmt(100 * num("share_constrained").median(), 0)))
    A(macro("XUncMed", fmt(num("x_uncertainty_median_m").median(), 1)))
    A(macro("SizeRatioMed", fmt(num("size_ratio_median").median()))); A(macro("SizeRatioIQR", iqr(num("size_ratio_median"), 2)))
    A(macro("SizeSlopeMed", fmt(num("size_depth_loglog_slope").median())))
    A(macro("SplitSpeed", fmt(cfg.max_plausible_speed_ms, 0)))
    # ---- data-collection summary
    dur = pd.Series([v["n_frames"] / v["fps"] for v in durations.values()])
    fpss = pd.Series([v["fps"] for v in durations.values()])
    A(macro("VideoSMin", fmt(dur.min(), 0))); A(macro("VideoSMax", fmt(dur.max(), 0)))
    A(macro("VideoSMed", fmt(dur.median(), 0)))
    A(macro("FPSMin", fmt(fpss.min(), 0))); A(macro("FPSMax", fmt(fpss.max(), 0)))
    if "camera_x_m" in C:
        sol = C[C.focal_source == "solved"]
        cx_, cy_, cz_ = (pd.to_numeric(sol[c]) for c in ("camera_x_m", "camera_y_m", "camera_z_m"))
        behind = -(cx_ + cfg.goal_inset_m)                 # beyond the left end net
        outside = cy_.abs() - cfg.field_width_m / 2        # outside the side net
        A(macro("CamBehindEnd", fmt(behind.median(), 1))); A(macro("CamBehindEndIQR", iqr(behind, 1)))
        A(macro("CamOutsideSide", fmt(outside.median(), 1))); A(macro("CamOutsideSideIQR", iqr(outside, 1)))
        A(macro("CamHeightRel", fmt(cz_.median(), 1)))
        # plain numbers for the TikZ field schematic (x from the left end net, y from the centre line)
        A(macro("CamXfig", f"{cx_.median() + cfg.goal_inset_m:.2f}"))
        A(macro("CamYfig", f"{cy_.median() if cy_.median() < 0 else -cy_.median():.2f}"))
        A(macro("HFOVhalf", f"{num('hfov_deg').median() / 2:.1f}"))
    # sensitivity: calibrated vs the earlier uncalibrated image-plane model, per flight
    U = pd.read_csv(cm / "flight_metrics_all_uncalibrated.csv")
    J = U.merge(M, on=["match", "start_frame", "end_frame"], suffixes=("_u", ""))
    rh = {c: spearmanr(J[c + "_u"], J[c], nan_policy="omit").correlation for c in LABEL if not c.endswith("_index")}
    A(macro("NModelMatched", len(J)))
    A(macro("RhoModelMin", fmt(min(rh.values())))); A(macro("RhoModelMax", fmt(max(rh.values()))))
    A(macro("RhoModelMinMetric", LABEL[min(rh, key=rh.get)].split(" (")[0].lower().replace("rms", "RMS")))
    A(macro("SpeedFactor", fmt((J.mean_speed_ms / J.mean_speed_ms_u).median(), 1)))
    A(macro("JitterFactor", fmt((J.jitter_rms_cm / J.jitter_rms_cm_u).median(), 1)))
    A(macro("FPS", fmt(np.median([v["fps"] for v in durations.values()]), 0)))
    for c, n in [("mean_speed_ms", "MeanSpeed"), ("p95_speed_ms", "PeakSpeed"), ("p95_acc_ms2", "PeakAcc"),
                 ("path_efficiency_1s", "PathEff"), ("jitter_rms_cm", "Jitter"), ("hover_rms_cm", "HoverRMS"),
                 ("sparc", "SPARC"), ("ldj", "LDJ"), ("hover_share", "HoverShare"),
                 ("mean_turn_rate_dps", "TurnRate"), ("height_std_m", "HeightSD")]:
        v = M[c].dropna()
        A(macro(f"Med{n}", fmt(v.median())))
        A(macro(f"IQR{n}", f"{fmt(v.quantile(.25))} to {fmt(v.quantile(.75))}"))
    # primitive time budget, weighted by flight time
    for p in ["hover", "cruise", "sprint", "climb", "descend", "turn"]:
        A(macro("Prim" + p.capitalize(), fmt(100 * (S[f"time_{p}"] * w).sum(), 0)))
    A(macro("PatternK", len(P) - 1))
    A(macro("PatternSil", fmt(P.silhouette.iloc[0])))
    A(macro("PatternSilByK", P.silhouette_by_k.iloc[0].replace("; ", ", ")))
    A(macro("NGoalsAll", int(S.n_goals.sum())))
    A(macro("NGoalsVerified", int(S.loc[S.index.isin(VERIFIED), "n_goals"].sum())))

    # ---- between-match differences table
    rows = []
    for r in D.itertuples():
        rows.append(f"{LABEL.get(r.metric, r.metric)} & {r.kruskal_H:.1f} & {pfmt(r.p)} & {r.epsilon_squared:.3f} & "
                    f"{fmt(r.between_match_cv)} & {fmt(r.within_match_cv_median)} \\\\")
    (GEN / "tab_match_diff.tex").write_text("\n".join(rows) + "\n")
    Dc = D.dropna(subset=["between_match_cv"])
    A(macro("NMetricsWithinGtBetween", int((Dc.within_match_cv_median > Dc.between_match_cv).sum())))
    A(macro("NMetricsDiff", len(Dc)))
    A(macro("MedianCVRatio", fmt((Dc.within_match_cv_median / Dc.between_match_cv).median(), 1)))
    big = D.sort_values("epsilon_squared", ascending=False).iloc[0]
    A(macro("LargestDiffMetric", LABEL.get(big.metric, big.metric)))
    A(macro("LargestDiffEps", fmt(big.epsilon_squared, 3)))

    # ---- descriptive table of flight metrics (pooled)
    rows = []
    for c in LABEL:
        v = M[c].dropna()
        rows.append(f"{LABEL[c]} & {len(v)} & {fmt(v.median())} & {fmt(v.quantile(.25))}--{fmt(v.quantile(.75))} & "
                    f"{fmt(v.std() / abs(v.mean())) if not c.endswith('_index') else '--'} \\\\")
    (GEN / "tab_metrics.tex").write_text("\n".join(rows) + "\n")

    # ---- role comparison, verified matches only
    V = M[M.match.isin(VERIFIED)]
    A(macro("NFlightsVerified", len(V)))
    A(macro("NGoalFlights", int((V.flight_role == "goal-scoring").sum())))
    A(macro("NAttemptFlights", int((V.flight_role == "attempt, no goal").sum())))
    A(macro("NOtherFlights", int((V.flight_role == "other").sum())))
    rows, sig, gva = [], [], {}
    for c in LABEL:
        g = [V.loc[V.flight_role == k, c].dropna() for k in ("goal-scoring", "attempt, no goal", "other")]
        p = kruskal(*[x for x in g if len(x) >= 3]).pvalue if sum(len(x) >= 3 for x in g) >= 2 else np.nan
        pg = (mannwhitneyu(g[0], g[2]).pvalue if len(g[0]) >= 3 and len(g[2]) >= 3 else np.nan)
        pa = (mannwhitneyu(g[0], g[1]).pvalue if len(g[0]) >= 3 and len(g[1]) >= 3 else np.nan)
        gva[c] = (g[0].median(), g[1].median(), pa)
        if np.isfinite(p) and p < 0.05:
            sig.append(LABEL[c])
        rows.append(f"{LABEL[c]} & {fmt(g[0].median())} & {fmt(g[1].median())} & {fmt(g[2].median())} & "
                    f"{pfmt(p)} & {pfmt(pg)} & {pfmt(pa)} \\\\")
    (GEN / "tab_roles.tex").write_text("\n".join(rows) + "\n")
    A(macro("RoleSigMetrics", ", ".join(sig) if sig else "none of the metrics"))
    A(macro("NRoleSig", len(sig)))
    A(macro("GvASpeedG", fmt(gva["mean_speed_ms"][0])))
    A(macro("GvASpeedA", fmt(gva["mean_speed_ms"][1])))
    ptxt = lambda v: "$p<0.001$" if v < 0.001 else f"$p={v:.3f}$"
    A(macro("GvASpeedP", ptxt(gva["mean_speed_ms"][2])))
    A(macro("GvAHoverG", fmt(100 * gva["hover_share"][0], 0)))
    A(macro("GvAHoverA", fmt(100 * gva["hover_share"][1], 0)))
    A(macro("GvAHoverP", ptxt(gva["hover_share"][2])))
    same = [LABEL[c] for c, v in gva.items() if np.isfinite(v[2]) and v[2] >= 0.05]
    A(macro("NGvASame", len(same)))
    A(macro("GvAMinPSame", fmt(min(gva[c][2] for c in gva if LABEL[c] in same), 2) if same else "--"))

    # ---- temporal trend within matches (fatigue / battery / adaptation)
    rows, pos, neg = [], {}, {}
    for c in ["control_index", "agility_index", "jitter_rms_cm", "p95_speed_ms", "sparc", "hover_share"]:
        rhos, ps = [], []
        for m in matches:
            d = M[M.match == m].dropna(subset=[c])
            if len(d) >= 10:
                r, p = spearmanr(d.start_s, d[c])
                rhos.append(r); ps.append(p)
        rhos, ps = np.array(rhos), np.array(ps)
        # pooled: time normalised to match length
        M["_tnorm"] = M.start_s / M.match.map({m: durations[m]["n_frames"] / durations[m]["fps"] for m in matches})
        rp, pp = spearmanr(M._tnorm, M[c], nan_policy="omit")
        pos[c], neg[c] = int(((ps < .05) & (rhos > 0)).sum()), int(((ps < .05) & (rhos < 0)).sum())
        rows.append(f"{LABEL[c]} & {fmt(np.median(rhos))} & {pos[c]} & {neg[c]} & {len(rhos)} & "
                    f"{fmt(rp)} ({pfmt(pp)}) \\\\")
    (GEN / "tab_trends.tex").write_text("\n".join(rows) + "\n")
    A(macro("JitterTrendPos", pos["jitter_rms_cm"])); A(macro("JitterTrendNeg", neg["jitter_rms_cm"]))
    A(macro("ControlTrendPos", pos["control_index"])); A(macro("ControlTrendNeg", neg["control_index"]))

    # ---- pattern table
    feats = ["mean_speed", "speed_cv", "vertical_share", "climb_balance", "straightness", "turn_per_m", "x_direction"]
    rows = []
    for r in P.itertuples():
        rows.append(f"P{r.pattern} & {r.name} & {100 * r.share:.0f} & " +
                    " & ".join(fmt(getattr(r, f), 0 if f == "turn_per_m" else 2) for f in feats) + " \\\\")
    (GEN / "tab_patterns.tex").write_text("\n".join(rows) + "\n")
    A(macro("HoverPatternPct", fmt(100 * P.loc[P.pattern == 0, "share"].iloc[0], 0)))

    # ---- example match
    e = summ[EXAMPLE]
    A(macro("ExMatch", EXAMPLE.replace("_", r"\_")))
    A(macro("ExFragments", e["n_fragments"])); A(macro("ExFlights", e["n_trajectories"]))
    A(macro("ExCamNear", fmt(e["camera_dist_left_m"], 1))); A(macro("ExCamFar", fmt(e["camera_dist_right_m"], 1)))
    A(macro("ExViewAngle", fmt(e["view_angle_deg"], 0))); A(macro("ExHFOV", fmt(e["hfov_deg"], 0)))
    A(macro("ExPPML", fmt(e["ppm_left"], 0))); A(macro("ExPPMR", fmt(e["ppm_right"], 0)))
    A(macro("RhoAgilityControl", fmt(M[["agility_index", "control_index"]].corr(method="spearman").iloc[0, 1])))
    (GEN / "numbers.tex").write_text("% generated by make_numbers.py -- do not edit\n" + "\n".join(mac) + "\n")

    # ---- figures
    ex = root / EXAMPLE / "plots"
    # Figures are flattened to RGB (no alpha channel) and the photo-based one is stored as JPEG:
    # pdfLaTeX has to split an alpha channel out of every RGBA PNG on each run, which made the
    # paper too slow for Overleaf's free compile-time limit.
    from PIL import Image
    for src, dst in [(ex / "08_ro1_trajectories.png", "ex_trajectories.jpg"),
                     (ex / "09_ro1_trajectory_examples.png", "ex_flights.png"),
                     (ex / "11_ro2_flight_performance.png", "ex_performance.png"),
                     (ex / "12_ro2_agility_vs_control.png", "ex_agility_control.png"),
                     (ex / "13_ro3_movement_primitives.png", "ex_primitives.png"),
                     (ex / "14_ro3_movement_patterns.png", "ex_patterns.png"),
                     (ex / "15_ro3_control_variation.png", "ex_variation.png"),
                     (cm / "plots" / "01_metrics_per_match.png", "cm_metrics.png"),
                     (cm / "plots" / "02_primitives_per_match.png", "cm_primitives.png"),
                     (cm / "plots" / "03_patterns_per_match.png", "cm_patterns.png"),
                     (root / EXAMPLE / "reference_frame.jpg", "ex_reference.jpg")]:
        if not src.exists():
            continue
        if src.suffix == ".jpg":
            shutil.copy2(src, FIG / dst)
            continue
        im = Image.open(src)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        if dst.endswith(".jpg"):
            im.save(FIG / dst, quality=90, optimize=True)
        else:
            im.save(FIG / dst, optimize=True)
    build_tikz_figures()
    print(f"wrote {GEN} and {FIG}")


def build_tikz_figures():
    """Precompile the TikZ drawings (figures/src/fig_*.tex) to figures/fig_*.pdf.

    main.tex includes the PDFs, so Overleaf never has to run TikZ. The field drawing uses the
    calibrated camera position from tables/numbers.tex, so it is rebuilt with the numbers."""
    import shutil as sh, subprocess
    src = FIG / "src"
    tex = sh.which("tectonic") or (str(Path.home() / "bin" / "tectonic")
                                    if (Path.home() / "bin" / "tectonic").exists() else None)
    cmd = [tex] if tex else ([sh.which("pdflatex"), "-interaction=nonstopmode"] if sh.which("pdflatex") else None)
    if cmd is None:
        print("no tectonic/pdflatex found: TikZ figures not rebuilt")
        return
    env = dict(os.environ, TECTONIC_CACHE_DIR=str(PAPER / ".tectonic_cache"))
    for f in sorted(src.glob("fig_*.tex")):
        r = subprocess.run(cmd + [f.name], cwd=src, env=env, capture_output=True, text=True)
        if r.returncode == 0:
            sh.copy2(src / (f.stem + ".pdf"), FIG / (f.stem + ".pdf"))
        else:
            print(f"failed to build {f.name}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
