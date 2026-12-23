"""Angular red coverage of the goal ring during each candidate goal event.

A real goal lights the whole hoop red; a red drone cage in front of a white
hoop only reddens an arc.  For every frame of each event the ring pixels are
binned by angle around the ring centre; a bin is red when red pixels
outnumber white ones.  red_cov = red bins / populated bins.

Usage: python tools/ring_coverage.py match_32 [video]  ->  results/<m>/data/goal_candidate_coverage.csv
"""
import json
import sys
sys.path.insert(0, '.')
import cv2
import numpy as np
import pandas as pd
from dsa.config import Config
from dsa.rings import Ring, measure_ring, ring_masks
from dsa.stabilize import warp

N_BINS = 16


def coverage(hsv, m, cfg):
    if m['mask'] is None or not np.isfinite(m['cx']):
        return np.nan, 0
    x0, y0, x1, y1 = m['bbox']
    white, red = ring_masks(hsv[y0:y1, x0:x1], cfg)
    ys, xs = np.nonzero(m['mask'])
    ang = np.arctan2(ys + y0 - m['cy'], xs + x0 - m['cx'])
    b = ((ang + np.pi) / (2 * np.pi) * N_BINS).astype(int) % N_BINS
    nr = np.bincount(b, red[ys, xs], N_BINS)
    nw = np.bincount(b, white[ys, xs], N_BINS)
    pop = (nr + nw) >= 3
    if pop.sum() < N_BINS // 2:          # too little of the hoop visible
        return np.nan, int(pop.sum())
    return float((nr[pop] > nw[pop]).sum() / pop.sum()), int(pop.sum())


def main(m, video=None):
    cfg = Config()
    d = f'results/{m}/'
    meta = json.load(open(d + 'data/video_meta.json'))
    rings = {r['name']: Ring(**r) for r in meta['rings']}
    H = np.load(d + 'cache/stabilisation.npz')['H']
    cand = d + 'data/goal_candidates.csv'
    try:
        ev = pd.read_csv(cand)
    except FileNotFoundError:
        ev = pd.read_csv(d + 'data/goal_events.csv')
    cap = cv2.VideoCapture(video or f'inputs/{m}.mp4')
    size = (int(meta['width'] * cfg.scale), int(meta['height'] * cfg.scale))
    rows = []
    for e in ev.itertuples():
        covs = []
        prev = None
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(e.onset_frame))
        for f in range(int(e.onset_frame), int(e.end_frame) + 1):
            ok, im = cap.read()
            if not ok:
                break
            hsv = cv2.cvtColor(warp(im, H[f], cfg, size), cv2.COLOR_BGR2HSV)
            mr = measure_ring(hsv, rings[e.ring], cfg, prev)
            if np.isfinite(mr['cx']):
                prev = (mr['cx'], mr['cy'])
            covs.append(coverage(hsv, mr, cfg)[0])
        c = np.array(covs, float)
        good = c[np.isfinite(c)]
        full = np.nonzero(c >= 0.8)[0]
        rows.append(dict(ring=e.ring, onset_frame=e.onset_frame, end_frame=e.end_frame,
                         onset_s=round(e.onset_s, 2),
                         first_full=int(e.onset_frame) + int(full[0]) if len(full) else np.nan,
                         last_full=int(e.onset_frame) + int(full[-1]) if len(full) else np.nan,
                         cov_max=np.nan if not len(good) else good.max(),
                         cov_p75=np.nan if not len(good) else np.percentile(good, 75),
                         n_full=int((good >= 0.8).sum()), n_frames=len(c)))
    out = pd.DataFrame(rows)
    out.to_csv(d + 'data/goal_candidate_coverage.csv', index=False)
    print(out.round(2).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])

