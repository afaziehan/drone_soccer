"""Goal events from the ring goal-light signal (white -> red)."""
import numpy as np
import pandas as pd


def detect_goal_events(ring_df, ring_name, fps, cfg):
    """Hysteresis threshold on the red fraction of one ring, merge blinks.

    Returns a DataFrame of goal events with onset / end frame & time.
    """
    d = ring_df[ring_df.ring == ring_name].sort_values("frame")
    # bridge short gaps (ring momentarily occluded / not found), else assume off
    red = d.red_frac.ffill(limit=cfg.goal_fill_gap).fillna(0).to_numpy()
    frames = d.frame.to_numpy()
    # light smoothing (3-frame median) against single-frame glitches
    if len(red) >= 3:
        red = np.median(np.vstack([np.r_[red[0], red[:-1]], red, np.r_[red[1:], red[-1]]]), axis=0)
    on, state, runs, start = np.zeros(len(red), bool), False, [], 0
    for i, v in enumerate(red):
        if not state and v >= cfg.goal_red_on:
            state, start = True, i
        elif state and v < cfg.goal_red_off:
            state = False
            runs.append([start, i - 1])
    if state:
        runs.append([start, len(red) - 1])
    # merge blinking pulses of the same goal light
    gap = cfg.goal_merge_gap_s * fps
    merged = []
    for r in runs:
        if merged and frames[r[0]] - frames[merged[-1][1]] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    # minimum total lit duration & separation
    events = []
    for s, e in merged:
        lit = int((red[s:e + 1] >= cfg.goal_red_off).sum())
        if lit < cfg.goal_min_frames:
            continue
        if events and (frames[s] - events[-1]["end_frame"]) < cfg.goal_min_separation_s * fps:
            events[-1]["end_frame"] = int(frames[e])
            continue
        events.append(dict(ring=ring_name, onset_frame=int(frames[s]), end_frame=int(frames[e]),
                           peak_red=float(red[s:e + 1].max())))
    ev = pd.DataFrame(events, columns=["ring", "onset_frame", "end_frame", "peak_red"])
    ev["onset_s"] = ev.onset_frame / fps
    ev["end_s"] = ev.end_frame / fps
    ev["light_duration_s"] = ev.end_s - ev.onset_s
    return ev
