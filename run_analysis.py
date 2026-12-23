#!/usr/bin/env python
"""Drone soccer analysis: goal-scoring sequences and flight trajectories / performance (RO1-RO3).

Usage:
    python run_analysis.py match_31.mp4
    python run_analysis.py match_31.mp4 --out results/match_31 --video-out
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from dsa.analysis import analyse_match
from dsa.config import Config
from dsa.flight import analyse_flights, save_flight
from dsa.goals import detect_goal_events
from dsa.pipeline import load_raw, process_video, save_raw
from dsa.plots import make_all
from dsa.plots_flight import make_flight_plots
from dsa.report import write_report
from dsa.rings import Ring


def goals_from_windows(ok, ring_df, fps):
    """Goal events from verified (ring, onset_frame, end_frame) windows."""
    rows = []
    for g in ok.sort_values(["ring", "onset_frame"]).itertuples():
        on, en = int(g.onset_frame), int(g.end_frame)
        r = ring_df[(ring_df.ring == g.ring) & ring_df.frame.between(on, en)]
        rows.append(dict(ring=g.ring, onset_frame=on, end_frame=en, peak_red=r.red_frac.max(),
                         onset_s=on / fps, end_s=en / fps, light_duration_s=(en - on + 1) / fps))
    return pd.DataFrame(rows)


def parse_ring(s, name):
    x, y, d = map(float, s.split(","))
    return Ring(name, x, y, d, 1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="input match video (mp4)")
    ap.add_argument("--out", help="output folder (default: results/<video name>)")
    ap.add_argument("--video-out", action="store_true", help="also write an annotated tracking video")
    ap.add_argument("--reuse", action="store_true",
                    help="skip video processing and re-run analysis/plots from saved CSVs")
    ap.add_argument("--teams", choices=["none", "colour"], default="none",
                    help="team estimation: none (default) or LED-colour clustering")
    ap.add_argument("--left-ring", help="manual left ring 'x,y,diameter' (reference frame, processing scale)")
    ap.add_argument("--right-ring", help="manual right ring 'x,y,diameter'")
    ap.add_argument("--stab-ymax", type=float,
                    help="match only reference features above this fraction of frame height (e.g. 0.6) "
                         "when foreground spectators fool the stabiliser")
    ap.add_argument("--verified-goals",
                    help="CSV (ring,onset_frame[,note]) of manually verified goals; detected events not "
                         "listed are dropped (all candidates are kept in data/goal_candidates.csv)")
    ap.add_argument("--window", type=float, help="seconds before a goal to analyse (default 5)")
    ap.add_argument("--ring-separation", type=float,
                    help="distance between the two ring centres in metres (default 6, the organiser's "
                         "8 x 4 m field); fixes the camera model used for metric trajectories (RO1-RO3). "
                         "0 = uncalibrated image-plane model")
    ap.add_argument("--no-flight", action="store_true",
                    help="skip the trajectory / flight-performance analysis (RO1-RO3)")
    a = ap.parse_args(argv)

    cfg = Config(team_mode=a.teams)
    if a.window:
        cfg.pre_goal_window_s = a.window
    if a.stab_ymax:
        cfg.stab_ref_ymax = a.stab_ymax
    if a.ring_separation is not None:
        cfg.ring_separation_m = a.ring_separation or None
    video = Path(a.video)
    out = Path(a.out) if a.out else Path("results") / video.stem
    out.mkdir(parents=True, exist_ok=True)

    rings_override = None
    if a.left_ring or a.right_ring:
        rings_override = [r for r in (parse_ring(a.left_ring, "left_goal") if a.left_ring else None,
                                      parse_ring(a.right_ring, "right_goal") if a.right_ring else None) if r]

    if a.reuse and (out / "data" / "video_meta.json").exists():
        meta, rings, ring_df, det_df, trk_df = load_raw(out)
        import cv2
        ref = cv2.imread(str(out / "reference_frame.jpg"))
    else:
        meta, rings, ring_df, det_df, trk_df, ref = process_video(
            video, cfg, out, rings_override, out / "annotated_tracking.mp4" if a.video_out else None)
        save_raw(out, meta, ring_df, det_df, trk_df)

    print("Detecting goals ...")
    goals = pd.concat([detect_goal_events(ring_df, r.name, meta["fps"], cfg) for r in rings],
                      ignore_index=True)
    if a.verified_goals:
        goals.to_csv(out / "data" / "goal_candidates.csv", index=False)
        ok = pd.read_csv(a.verified_goals)
        if "end_frame" in ok:      # explicit goal windows (refined onsets, split merged events)
            goals = goals_from_windows(ok, ring_df, meta["fps"])
            print(f"  verified goals: {len(goals)} explicit goal windows")
        else:
            keep = [((ok.ring == g.ring) & ((ok.onset_frame - g.onset_frame).abs() <= 3)).any()
                    for g in goals.itertuples()]
            print(f"  verified-goals filter: kept {sum(keep)}/{len(goals)} candidates")
            goals = goals[keep].reset_index(drop=True)
    for r in rings:
        print(f"  {r.name}: {(goals.ring == r.name).sum()} goals")

    print("Analysing goal sequences ...")
    G, P, A, T, trk = analyse_match(meta, rings, ring_df, trk_df, goals, cfg)
    d = out / "data"
    goals.to_csv(d / "goal_events.csv", index=False)
    G.to_csv(d / "goal_sequences.csv", index=False)
    P.to_csv(d / "goal_sequence_paths.csv", index=False)
    A.to_csv(d / "scoring_attempts.csv", index=False)
    T.to_csv(d / "track_colours_teams.csv", index=False)

    flight = None
    if not a.no_flight:
        print("Reconstructing flight trajectories & performance (RO1-RO3) ...")
        flight = analyse_flights(meta, rings, ring_df, trk_df, G, A, cfg)
        save_flight(out, flight)
        if not flight["T"].empty:
            s = flight["summary"]
            print(f"  {s['n_trajectories']} flights from {s['n_fragments']} fragments, "
                  f"{len(flight['P'])} movement patterns")

    print("Plotting ...")
    make_all(out, meta, rings, ring_df, goals, G, P, A, trk, ref, cfg)
    if flight is not None:
        make_flight_plots(out, flight, rings, ref, meta["fps"])
    write_report(out, video, meta, rings, G, A, cfg, flight)
    print(f"Done. Results in {out}/  (report.md, data/*.csv, plots/*.png)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
