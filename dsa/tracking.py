"""Multi-drone tracking: constant-velocity Kalman filter + Hungarian matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment


class _Track:
    _next_id = 1

    def __init__(self, det, frame):
        self.id = _Track._next_id
        _Track._next_id += 1
        self.x = np.array([det["x"], det["y"], 0.0, 0.0])
        self.P = np.diag([25.0, 25.0, 400.0, 400.0])
        self.missed = 0
        self.history = []          # (frame, x, y, measured, det)
        self._add(frame, det)

    def _add(self, frame, det):
        self.history.append((frame, self.x[0], self.x[1], det is not None, det))

    def predict(self, F, Q):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, Hm, R):
        y = z - Hm @ self.x
        S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ Hm) @ self.P


class Tracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.Q = np.diag([4.0, 4.0, 9.0, 9.0])
        self.R = np.diag([9.0, 9.0])
        self.active, self.finished = [], []
        _Track._next_id = 1

    def step(self, frame, dets):
        for t in self.active:
            t.predict(self.F, self.Q)
        nT, nD = len(self.active), len(dets)
        assigned_t, assigned_d = set(), set()
        if nT and nD:
            cost = np.zeros((nT, nD))
            for i, t in enumerate(self.active):
                for j, d in enumerate(dets):
                    cost[i, j] = np.hypot(t.x[0] - d["x"], t.x[1] - d["y"])
            # allow larger gates for coasting tracks
            gate = np.array([self.cfg.max_match_dist * (1 + 0.15 * t.missed) for t in self.active])
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] <= gate[i]:
                    t = self.active[i]
                    t.update(np.array([dets[j]["x"], dets[j]["y"]]), self.Hm, self.R)
                    t.missed = 0
                    t._add(frame, dets[j])
                    assigned_t.add(i)
                    assigned_d.add(j)
        survivors = []
        for i, t in enumerate(self.active):
            if i not in assigned_t:
                t.missed += 1
                t.x[2:] *= 0.9                     # damp velocity while coasting
                t._add(frame, None)
            if t.missed > self.cfg.max_missed:
                self._finish(t)
            else:
                survivors.append(t)
        self.active = survivors
        for j, d in enumerate(dets):
            if j not in assigned_d:
                self.active.append(_Track(d, frame))

    def _finish(self, t):
        # drop the trailing coasted samples
        while t.history and not t.history[-1][3]:
            t.history.pop()
        meas = [(h[1], h[2]) for h in t.history if h[3]]
        if len(meas) < self.cfg.min_track_len:
            return
        xy = np.array(meas)
        motion = np.ptp(xy[:, 0]) + np.ptp(xy[:, 1])
        if motion >= self.cfg.min_track_motion:      # drop static artefacts / parked drones
            self.finished.append(t)

    def close(self):
        for t in self.active:
            self._finish(t)
        self.active = []
        return self.finished
