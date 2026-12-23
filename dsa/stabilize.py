"""Camera stabilisation.

The match video is filmed with a hand-held phone, so every frame is mapped
onto a single reference frame with an ORB-feature homography (RANSAC).
All later measurements (ring, drones, trajectories) live in this common,
camera-motion-free coordinate system.
"""
import cv2
import numpy as np


def _gray(frame, scale):
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class Stabilizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.orb = cv2.ORB_create(cfg.orb_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _match(self, k1, d1, k2, d2):
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
            return None, 0
        pairs = self.bf.knnMatch(d1, d2, k=2)
        good = [p[0] for p in pairs
                if len(p) == 2 and p[0].distance < self.cfg.ratio_test * p[1].distance]
        if len(good) < 12:
            return None, 0
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.cfg.ransac_thresh)
        if H is None:
            return None, 0
        return H, int(mask.sum())

    def run(self, video_path, bg_step, progress=None):
        """Return (homographies[N,3,3], inliers[N], background samples list)."""
        cfg = self.cfg
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cfg.reference_frame)
        ok, ref = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read {video_path}")
        ref_small, ref_g = _gray(ref, cfg.scale)
        size = (ref_small.shape[1], ref_small.shape[0])
        mask = None
        if cfg.stab_ref_ymax < 1.0:
            mask = np.zeros_like(ref_g)
            mask[:int(cfg.stab_ref_ymax * mask.shape[0])] = 255
        kr, dr = self.orb.detectAndCompute(ref_g, mask)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        Hs, inl, samples = [], [], []
        prev = None  # (keypoints, descriptors, H_prev->ref)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small, g = _gray(frame, cfg.scale)
            k, d = self.orb.detectAndCompute(g, None)
            H, ninl = self._match(k, d, kr, dr)
            if (H is None or ninl < cfg.min_inliers) and prev is not None:
                # fall back: chain through the previous frame
                Hp, np_inl = self._match(k, d, prev[0], prev[1])
                if Hp is not None and np_inl >= ninl:
                    H, ninl = prev[2] @ Hp, np_inl
            if H is None:
                H = prev[2] if prev is not None else np.eye(3)
            Hs.append(H)
            inl.append(ninl)
            prev = (k, d, H)
            if i % bg_step == 0:
                samples.append(cv2.warpPerspective(small, H, size))
            i += 1
            if progress and i % 100 == 0:
                progress(i, n)
        cap.release()
        return np.array(Hs), np.array(inl), samples, ref_small


def warp(frame, H, cfg, size):
    small = cv2.resize(frame, None, fx=cfg.scale, fy=cfg.scale, interpolation=cv2.INTER_AREA)
    return cv2.warpPerspective(small, H, size)
