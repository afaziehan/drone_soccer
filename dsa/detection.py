"""Drone detection.

Drones are 20 cm spherical cages carrying bright coloured LEDs (blue rim,
red / green / blue inner lights).  In the stabilised frame a drone is a
cluster of *saturated, bright* pixels that is *not part of the static scene*:

    candidate = LED-coloured  AND  differs from temporal-median background
                AND NOT a fixed light (LED poles, light bars, rings)

Candidate pixels are morphologically closed into blobs; each blob is one
detection with a centroid, size and LED-colour signature (red / green / blue
pixel shares) that is later used to estimate the team.
"""
import cv2
import numpy as np


class BackgroundModel:
    def __init__(self, samples, cfg):
        stack = np.stack(samples)
        self.median = np.median(stack, axis=0).astype(np.uint8)
        # pixels that are LED-lit very often are fixed lights, not drones
        freq = np.zeros(stack.shape[1:3], np.float32)
        valid = np.zeros_like(freq)
        for img in samples:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            freq += _led_mask(hsv, cfg)
            valid += img.any(axis=2)
        freq /= np.maximum(valid, 1)
        static = (freq > cfg.static_led_freq).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.static_dilate,) * 2)
        self.static = cv2.dilate(static, k).astype(bool)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.static_near_px,) * 2)
        self.near_static = cv2.dilate(static, k2).astype(bool)
        self.static_freq = freq


def _led_mask(hsv, cfg):
    return (hsv[..., 1] > cfg.led_s_min) & (hsv[..., 2] > cfg.led_v_min)


def colour_shares(hsv_px):
    """Shares of red / green / blue LED pixels among the given HSV pixels."""
    h = hsv_px[:, 0].astype(int)
    red = ((h < 10) | (h > 160)).sum()
    green = ((h >= 35) & (h < 90)).sum()
    blue = ((h >= 90) & (h <= 135)).sum()
    tot = max(red + green + blue, 1)
    return red / tot, green / tot, blue / tot


def detect_drones(frame, hsv, bg, cfg, exclude=None):
    """Return list of detections: dict(x, y, area, w, h, r, g, b)."""
    led = _led_mask(hsv, cfg)
    diff = cv2.absdiff(frame, bg.median).max(axis=2) > cfg.fg_diff
    valid = frame.any(axis=2)                      # inside warped image
    cand = led & diff & ~bg.static & valid
    if exclude is not None:
        cand &= ~exclude
    cand = cand.astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_kernel,) * 2)
    blobs = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(blobs, 8)
    dets = []
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if not (cfg.min_blob_area <= area <= cfg.max_blob_area):
            continue
        sel = (lab == j) & cand.astype(bool)
        npx = int(sel.sum())
        if npx < 12:
            continue
        # residue of a fixed light (parallax of the LED poles near the camera)
        if bg.near_static[sel].mean() > cfg.max_static_overlap:
            continue
        ys, xs = np.nonzero(sel)
        r, g, b = colour_shares(hsv[ys, xs])
        # every drone carries blue/green LEDs; pure-red blobs are the red
        # roof light strips or a lit goal ring, hue-less blobs are people
        if r > cfg.max_red_share or (r + g + b) == 0:
            continue
        dets.append(dict(x=float(xs.mean()), y=float(ys.mean()), area=int(area), led_px=npx,
                         w=int(stats[j, cv2.CC_STAT_WIDTH]), h=int(stats[j, cv2.CC_STAT_HEIGHT]),
                         r=r, g=g, b=b))
    return _merge_close(dets, cfg.merge_dist)


def _merge_close(dets, dist):
    """Merge fragments of the same cage (LEDs split by dark mesh)."""
    merged = True
    while merged and len(dets) > 1:
        merged = False
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = dets[i], dets[j]
                lim = dist + 0.25 * (max(a["w"], a["h"]) + max(b["w"], b["h"]))
                if np.hypot(a["x"] - b["x"], a["y"] - b["y"]) < lim:
                    wa, wb = a["led_px"], b["led_px"]
                    t = wa + wb
                    m = {k: (a[k] * wa + b[k] * wb) / t for k in ("x", "y", "r", "g", "b")}
                    m.update(area=a["area"] + b["area"], led_px=t,
                             w=max(a["w"], b["w"]), h=max(a["h"], b["h"]))
                    dets[i] = m
                    del dets[j]
                    merged = True
                    break
            if merged:
                break
    return dets
