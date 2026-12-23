"""Video -> per-frame measurements (ring state, drone detections, tracks)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .detection import BackgroundModel, detect_drones
from .rings import Ring, locate_rings, measure_ring
from .stabilize import Stabilizer, warp
from .tracking import Tracker


def _progress(tag):
    def f(i, n):
        print(f"\r  {tag}: {i}/{n} frames ({100 * i / max(n, 1):.0f}%)", end="", flush=True)
    return f


def stabilise(video, cfg, cache_dir):
    cache = Path(cache_dir) / "stabilisation.npz"
    cache_imgs = Path(cache_dir) / "bg_samples.npz"
    if cache.exists() and cache_imgs.exists():
        z = np.load(cache)
        s = np.load(cache_imgs)
        print("  stabilisation: loaded from cache")
        return z["H"], z["inliers"], list(s["samples"]), s["ref"]
    Hs, inl, samples, ref = Stabilizer(cfg).run(video, cfg.bg_sample_step, _progress("stabilise"))
    print()
    np.savez_compressed(cache, H=Hs, inliers=inl)
    np.savez_compressed(cache_imgs, samples=np.stack(samples), ref=ref)
    return Hs, inl, samples, ref


def process_video(video, cfg, out_dir, rings_override=None, annotate_path=None):
    out_dir = Path(out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meta = dict(video=str(video), fps=fps, n_frames=n,
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), scale=cfg.scale)

    print("[1/3] Stabilising camera motion ...")
    Hs, inliers, samples, ref = stabilise(video, cfg, cache_dir)
    size = (ref.shape[1], ref.shape[0])
    cv2.imwrite(str(out_dir / "reference_frame.jpg"), ref)

    print("[2/3] Locating goal rings & background model ...")
    rings = rings_override or locate_rings(samples, cfg)
    if not rings:
        raise RuntimeError("no goal rings found - pass --ring manually")
    for r in rings:
        print(f"  {r.name}: centre=({r.cx:.0f},{r.cy:.0f}) diameter={r.major:.0f}px support={r.support:.2f}")
    bg = BackgroundModel(samples, cfg)
    cv2.imwrite(str(out_dir / "cache" / "background_median.jpg"), bg.median)

    print("[3/3] Measuring rings, detecting & tracking drones ...")
    tracker = Tracker(cfg)
    ring_rows, det_rows = [], []
    writer = None
    if annotate_path:
        writer = cv2.VideoWriter(str(annotate_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    prog = _progress("analyse")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ex_k = np.ones((cfg.ring_exclude_px, cfg.ring_exclude_px), np.uint8)
    prev_ring = {}
    for i in range(len(Hs)):
        ok, frame = cap.read()
        if not ok:
            break
        w = warp(frame, Hs[i], cfg, size)
        hsv = cv2.cvtColor(w, cv2.COLOR_BGR2HSV)
        exclude = np.zeros(w.shape[:2], bool)
        ring_state = {}
        for r in rings:
            m = measure_ring(hsv, r, cfg, prev_ring.get(r.name))
            if not np.isnan(m["cx"]):
                prev_ring[r.name] = (m["cx"], m["cy"])
            ring_rows.append(dict(frame=i, ring=r.name, cx=m["cx"], cy=m["cy"], major=m["major"],
                                  minor=m["minor"], angle=m["angle"], red_frac=m["red_frac"],
                                  n_px=m["n_px"]))
            ring_state[r.name] = m
            if m["mask"] is not None:
                x0, y0, x1, y1 = m["bbox"]
                exclude[y0:y1, x0:x1] |= cv2.dilate(m["mask"].astype(np.uint8), ex_k).astype(bool)
        dets = detect_drones(w, hsv, bg, cfg, exclude)
        for d in dets:
            det_rows.append(dict(frame=i, **d))
        tracker.step(i, dets)
        if writer is not None:
            _annotate(w, i, fps, dets, tracker, ring_state, rings, cfg)
            writer.write(w)
        if i % 50 == 0:
            prog(i, n)
    prog(n, n)
    print()
    cap.release()
    if writer is not None:
        writer.release()

    tracks = tracker.close()
    trk_rows = []
    for t in tracks:
        for f, x, y, measured, d in t.history:
            trk_rows.append(dict(track_id=t.id, frame=f, x=x, y=y, measured=measured,
                                 r=d["r"] if d else np.nan, g=d["g"] if d else np.nan,
                                 b=d["b"] if d else np.nan,
                                 size=max(d["w"], d["h"]) if d else np.nan))
    ring_df = pd.DataFrame(ring_rows)
    det_df = pd.DataFrame(det_rows)
    trk_df = pd.DataFrame(trk_rows)
    for df in (ring_df, det_df, trk_df):
        if len(df):
            df["time_s"] = df.frame / fps
    meta["stabilisation_inliers_median"] = float(np.median(inliers))
    meta["rings"] = [r.__dict__ for r in rings]
    meta["rings"] = [{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                      for k, v in r.items()} for r in meta["rings"]]
    return meta, rings, ring_df, det_df, trk_df, ref


def _annotate(img, i, fps, dets, tracker, ring_state, rings, cfg):
    for r in rings:
        m = ring_state[r.name]
        if not np.isnan(m["cx"]):
            lit = (m["red_frac"] or 0) >= cfg.goal_red_on
            col = (0, 0, 255) if lit else (255, 255, 255)
            cv2.circle(img, (int(m["cx"]), int(m["cy"])), int(m["major"] / 2 + 6), col, 2)
            if lit:
                cv2.putText(img, "GOAL LIGHT", (int(m["cx"]) - 45, int(m["cy"] - m["major"] / 2 - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    for t in tracker.active:
        pts = [(int(h[1]), int(h[2])) for h in t.history[-30:]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, b, (0, 255, 255), 1)
        if t.missed == 0:
            cv2.circle(img, pts[-1], 14, (0, 255, 255), 1)
            cv2.putText(img, str(t.id), (pts[-1][0] + 10, pts[-1][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(img, f"t={i / fps:6.2f}s  frame {i}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)


def save_raw(out_dir, meta, ring_df, det_df, trk_df):
    out_dir = Path(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    ring_df.to_csv(out_dir / "data" / "ring_state_per_frame.csv", index=False)
    det_df.to_csv(out_dir / "data" / "drone_detections.csv", index=False)
    trk_df.to_csv(out_dir / "data" / "drone_tracks.csv", index=False)
    with open(out_dir / "data" / "video_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)


def load_raw(out_dir):
    out_dir = Path(out_dir) / "data"
    with open(out_dir / "video_meta.json") as f:
        meta = json.load(f)
    rings = [Ring(**r) for r in meta["rings"]]
    return (meta, rings, pd.read_csv(out_dir / "ring_state_per_frame.csv"),
            pd.read_csv(out_dir / "drone_detections.csv"), pd.read_csv(out_dir / "drone_tracks.csv"))
