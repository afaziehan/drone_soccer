"""Goal-ring localisation and per-frame goal-light measurement.

The goal rings are LED hoops that glow WHITE normally and turn RED when the
sensor registers a goal (the drone fully passes through).  The rings hang
from the cage roof and swing, so they are re-located in every frame inside a
search window around their (stabilised) anchor position.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np


def ring_masks(hsv, cfg):
    """Split lit hoop pixels into white and red (goal light).

    'lit' is deliberately generous (finds the hoop); a lit pixel counts as
    red when its hue is red and it is at least moderately saturated, so the
    pale pink of an over-exposed red hoop still counts as red.
    """
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red_hue = (h < 10) | (h > 165)
    bright_white = (s < cfg.white_s_max) & (v > cfg.white_v_min)
    red = red_hue & (s >= cfg.red_s_min) & (v > cfg.red_v_min)
    white = bright_white & ~red
    return white, red


def _ring_like_components(mask, min_area=60, min_axis=16, max_axis=200):
    """Yield (ellipse, component_mask, area) for hollow elliptical blobs."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp = (lab == j).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = max(cnts, key=len)
        if len(pts) < 20:
            continue
        (cx, cy), (a1, a2), ang = cv2.fitEllipse(pts)
        major, minor = max(a1, a2), min(a1, a2)
        if not (min_axis <= major <= max_axis) or minor < 0.35 * major:
            continue
        ell_area = np.pi * major * minor / 4
        fill = area / max(ell_area, 1)
        if fill > 0.75:            # filled blob, not a hoop
            continue
        # hollow centre: a small disc around the centre must be mostly dark
        disc = np.zeros_like(comp)
        cv2.circle(disc, (int(round(cx)), int(round(cy))), max(2, int(0.2 * minor)), 1, -1)
        if disc.sum() and (comp & disc).sum() / disc.sum() > 0.3:
            continue
        yield ((cx, cy), (major, minor), ang), comp, area


@dataclass
class Ring:
    name: str
    cx: float
    cy: float
    major: float        # px, ~ 0.40 m (the vertical extent stays the true diameter)
    support: float      # fraction of sample frames where it was found


def locate_rings(samples, cfg, max_rings=2):
    """Find goal rings from stabilised sample frames (clustering detections)."""
    cands = []                      # (cx, cy, major, sample index)
    for k, img in enumerate(samples):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        white, red = ring_masks(hsv, cfg)
        for (c, ax, _), _, _ in _ring_like_components(white | red):
            cands.append((c[0], c[1], ax[0], k))
    if not cands:
        return []
    cands = np.array(cands)
    clusters = []
    used = np.zeros(len(cands), bool)
    for i in np.argsort(-cands[:, 2]):
        if used[i]:
            continue
        d = np.hypot(cands[:, 0] - cands[i, 0], cands[:, 1] - cands[i, 1])
        members = (~used) & (d < max(cands[i, 2], 30))
        used |= members
        clusters.append(cands[members])
    clusters.sort(key=lambda c: len(np.unique(c[:, 3])), reverse=True)
    rings = []
    for c in clusters[:max_rings]:
        support = len(np.unique(c[:, 3])) / len(samples)
        if support < 0.15:
            continue
        rings.append([np.median(c[:, 0]), np.median(c[:, 1]),
                      np.percentile(c[:, 2], 75), support])
    rings.sort(key=lambda r: r[0])
    names = ["left_goal", "right_goal"] if len(rings) == 2 else [f"goal_{k}" for k in range(len(rings))]
    return [Ring(n, *r) for n, r in zip(names, rings)]


def measure_ring(hsv, ring, cfg, prev=None):
    """Return dict(cx, cy, major, minor, angle, red_frac, n_px) for one frame."""
    H, W = hsv.shape[:2]
    r = cfg.ring_search_factor * ring.major
    x0, x1 = int(max(0, ring.cx - r)), int(min(W, ring.cx + r))
    y0, y1 = int(max(0, ring.cy - r)), int(min(H, ring.cy + r))
    sub = hsv[y0:y1, x0:x1]
    out = dict(cx=np.nan, cy=np.nan, major=np.nan, minor=np.nan, angle=np.nan,
               red_frac=np.nan, n_px=0, mask=None, bbox=(x0, y0, x1, y1))
    if sub.size == 0:
        return out
    white, red = ring_masks(sub, cfg)
    lit = (white | red).astype(np.uint8)
    # join small gaps in the hoop (occluding net wires / drones)
    lit_c = cv2.morphologyEx(lit, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    best, best_score = None, -1
    for ell, comp, area in _ring_like_components(lit_c, min_axis=0.5 * ring.major,
                                                  max_axis=1.6 * ring.major):
        (cx, cy), (ma, mi), ang = ell
        dist = np.hypot(cx + x0 - ring.cx, cy + y0 - ring.cy)
        if dist > cfg.ring_max_offset * ring.major:   # not this hoop
            continue
        if prev is not None:                          # temporal continuity
            dist = np.hypot(cx + x0 - prev[0], cy + y0 - prev[1])
        score = area / (1 + dist / ring.major)
        if score > best_score:
            best, best_score = (ell, comp), score
    if best is None:
        # fall back: the hoop is merged with a background light strip or seen
        # edge-on -> keep only lit pixels in a disc around its last position
        pcx, pcy = prev if prev is not None else (ring.cx, ring.cy)
        disc = np.zeros_like(lit_c)
        cv2.circle(disc, (int(pcx - x0), int(pcy - y0)), int(0.65 * ring.major), 1, -1)
        comp = (lit_c & disc).astype(bool)
        if comp.sum() < 40:
            return out
        ys, xs = np.nonzero(comp)
        best = (((xs.mean(), ys.mean()), (ring.major, np.nan), np.nan), comp.astype(np.uint8))
    (cx, cy), (ma, mi), ang = best[0]
    comp = best[1].astype(bool) & lit.astype(bool)
    nw, nr = int((white & comp).sum()), int((red & comp).sum())
    tot = nw + nr
    out.update(cx=cx + x0, cy=cy + y0, major=max(ma, mi), minor=min(ma, mi), angle=ang,
               red_frac=(nr / tot) if tot else np.nan, n_px=tot, mask=comp)
    return out


def ring_to_dict(ring):
    return asdict(ring)
