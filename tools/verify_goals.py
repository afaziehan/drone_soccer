"""Contact sheets of ring crops (stabilised) around each detected goal event.

Usage: python tools/verify_goals.py match_33          ->  results/match_33/verify/sheet_*.jpg
       python tools/verify_goals.py match_33 0 5 7    ->  verify/dense.jpg (12 frames per listed event)
"""
import sys; sys.path.insert(0, '.')
import cv2, numpy as np, pandas as pd
from dsa.stabilize import warp
from dsa.config import Config as _C
cfg = _C()
m = sys.argv[1]
d = f'results/{m}/'
H = np.load(d + 'cache/stabilisation.npz')['H']
ev = pd.read_csv(d + 'data/goal_events.csv')
rs = pd.read_csv(d + 'data/ring_state_per_frame.csv')
cap = cv2.VideoCapture(f'inputs/{m}.mp4')
def crop(ring, f):
    f = min(max(f, 0), len(H) - 1); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
    im = warp(im, H[min(max(f,0), len(H)-1)], cfg, (960, 540))
    r = rs[(rs.ring == ring) & (rs.frame == f)]
    cx, cy = (int(r.cx.iloc[0]), int(r.cy.iloc[0])) if len(r) and not np.isnan(r.cx.iloc[0]) else (480, 270)
    p = cv2.copyMakeBorder(im, 100, 100, 100, 100, cv2.BORDER_CONSTANT)
    c = p[cy:cy + 200, cx:cx + 200].copy()
    cv2.putText(c, str(f), (3, 15), 0, 0.45, (0, 255, 255), 1)
    return c


def sheets():
    rows = []
    for i, e in ev.iterrows():
        o, en = int(e.onset_frame), int(e.end_frame)
        fs = [o - 20, o - 3, o + 3, (o + en) // 2, en + 10]
        row = np.hstack([crop(e.ring, f) for f in fs])
        lab = np.zeros((20, row.shape[1], 3), np.uint8)
        cv2.putText(lab, f'#{i} {e.ring} t={e.onset_s:.1f}s dur={e.light_duration_s:.2f}s', (3, 15), 0, 0.5, (255, 255, 255), 1)
        rows.append(np.vstack([lab, row]))
    for k in range(0, len(rows), 6):
        cv2.imwrite(d + f'verify/sheet_{k//6}.jpg', np.vstack(rows[k:k + 6]))


def dense(ids, n=12, out='dense.jpg'):
    """Denser strip (n frames over each event) for the listed event indices."""
    rows = []
    for i in ids:
        e = ev.iloc[i]
        o, en = int(e.onset_frame), int(e.end_frame)
        t = [cv2.resize(crop(e.ring, int(f)), (130, 130)) for f in np.linspace(o - 5, en + 5, n)]
        row = np.hstack(t)
        cv2.putText(row, f'#{i}', (3, 125), 0, 0.6, (0, 255, 0), 2)
        rows.append(row)
    cv2.imwrite(d + 'verify/' + out, np.vstack(rows))


if __name__ == '__main__':
    if len(sys.argv) > 2:          # python tools/verify_goals.py match_33 0 5 7
        dense([int(x) for x in sys.argv[2:]])
    else:
        sheets()
