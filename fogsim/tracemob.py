"""Trace-driven mobility (mobility = "trace").

Vehicles follow real trajectories produced by SUMO on a real road network
(see sumo_traces/make_sumo_traces.py). The map is covered by square fog cells of
`cell_size` metres. Handovers use a hysteresis margin: the serving cell changes
only once the vehicle is `trace_ho_hyst_m` metres outside it (as in A3-style
handover with an offset), which avoids ping-pong on roads along cell borders.

Vehicles are split, once and independently of the simulation seed, into
  train : data for the mobility predictor (empirical futures),
  calib : split-conformal calibration of that predictor,
  test  : trajectories of the simulated agents (the seed picks which ones).

TracePredictor replaces the model-based rollouts of the Manhattan predictor by
an empirical (nearest-neighbour) conditional distribution: the futures of the
m training states that are most similar to the current observable state
(serving cell, position, heading, speed). Its output and its conformal
calibration are exactly those of MobilityPredictor, so the policies are unchanged.
"""
import bisect
import csv
import dataclasses
import math
import os
import random

import numpy as np

from .mobility import Geometry
from .predictors import BUCKETS, MobilityPredictor, MobPrediction, _q, bucket_of, conformal_quantile

_WORLDS = {}


class TState:
    __slots__ = ("x", "y", "ux", "uy", "v", "cell", "moving")

    def __init__(self, x, y, ux, uy, v, cell):
        self.x, self.y, self.ux, self.uy, self.v, self.cell = x, y, ux, uy, v, cell
        self.moving = v > 0.3


def _load_csv(path):
    data = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["veh"], []).append((float(r["t"]), float(r["x"]), float(r["y"]), float(r["speed"])))
    out = {}
    for v, rows in data.items():
        rows.sort()
        a = np.array(rows, dtype=float)
        if len(a) >= 10:
            out[v] = a
    return out


class TraceTrajectory:
    def __init__(self, world, arr, t0):
        geo, hyst = world.geo, world.cfg.trace_ho_hyst_m
        self.geo = geo
        t = arr[:, 0] - t0
        x = arr[:, 1] - world.x0
        y = arr[:, 2] - world.y0
        v = arr[:, 3]
        # heading = direction of the last movement (kept while stopped)
        dx, dy = np.gradient(x), np.gradient(y)
        nrm = np.hypot(dx, dy)
        ux, uy = np.zeros_like(x), np.zeros_like(y)
        lx, ly = 1.0, 0.0
        for k in range(len(x)):
            if nrm[k] > 0.05:
                lx, ly = dx[k] / nrm[k], dy[k] / nrm[k]
            ux[k], uy[k] = lx, ly
        self.t, self.x, self.y, self.v, self.ux, self.uy = (list(map(float, a)) for a in (t, x, y, v, ux, uy))
        cs = geo.cs
        serving = geo.cell_of(self.x[0], self.y[0])
        self.start_node = serving
        self.ho_t, self.ho_from, self.ho_to = [], [], []
        prev_out = 0.0
        for k in range(1, len(self.t)):
            c = geo.cell_of(self.x[k], self.y[k])
            if c == serving:
                prev_out = 0.0
                continue
            sx, sy = serving % geo.nx, serving // geo.nx
            ox = max(sx * cs - self.x[k], 0.0, self.x[k] - (sx + 1) * cs)
            oy = max(sy * cs - self.y[k], 0.0, self.y[k] - (sy + 1) * cs)
            out = math.hypot(ox, oy)
            if out >= hyst:
                frac = (hyst - prev_out) / (out - prev_out) if out > prev_out else 1.0
                th = self.t[k - 1] + min(max(frac, 0.0), 1.0) * (self.t[k] - self.t[k - 1])
                self.ho_t.append(th)
                self.ho_from.append(serving)
                self.ho_to.append(c)
                serving = c
                prev_out = 0.0
            else:
                prev_out = out

    def node_at(self, t):
        k = bisect.bisect_right(self.ho_t, t)
        return self.start_node if k == 0 else self.ho_to[k - 1]

    def next_ho(self, t):
        k = bisect.bisect_right(self.ho_t, t)
        if k < len(self.ho_t):
            return self.ho_t[k], self.ho_to[k]
        return math.inf, None

    def state_at(self, t):
        T = self.t
        k = bisect.bisect_right(T, t) - 1
        if k < 0:
            k, f = 0, 0.0
        elif k >= len(T) - 1:
            k, f = len(T) - 2, 1.0
        else:
            f = (t - T[k]) / (T[k + 1] - T[k])
        lerp = lambda a: a[k] + (a[k + 1] - a[k]) * f  # noqa: E731
        return TState(lerp(self.x), lerp(self.y), self.ux[k], self.uy[k], lerp(self.v), self.node_at(t))

    @property
    def t_end(self):
        return self.t[-1]


class TraceWorld:
    """Loaded once per process and trace file; shared by all runs."""

    def __init__(self, cfg):
        path = cfg.trace_file
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"trace file not found: '{path}' (set Config.trace_file)")
        self.raw = _load_csv(path)
        allxy = np.concatenate([a[:, 1:3] for a in self.raw.values()])
        self.x0, self.y0 = allxy[:, 0].min(), allxy[:, 1].min()
        W = allxy[:, 0].max() - self.x0
        H = allxy[:, 1].max() - self.y0
        cs = cfg.cell_size
        nx, ny = max(1, int(math.ceil(W / cs))), max(1, int(math.ceil(H / cs)))
        self.cfg = dataclasses.replace(cfg, grid_nx=nx, grid_ny=ny)
        self.geo = Geometry(self.cfg)
        allv = np.concatenate([a[:, 3] for a in self.raw.values()])
        self.v_max = float(np.max(allv)) * 1.05 + 0.5
        ids = sorted(self.raw)
        random.Random(12345).shuffle(ids)
        n = len(ids)
        n_tr, n_ca = int(0.3 * n), int(0.2 * n)
        self.ids_train, self.ids_calib, self.ids_test = ids[:n_tr], ids[n_tr:n_tr + n_ca], ids[n_tr + n_ca:]
        t0 = cfg.trace_t0
        self.train = [TraceTrajectory(self, self.raw[i], t0) for i in self.ids_train]
        self.calib = [TraceTrajectory(self, self.raw[i], t0) for i in self.ids_calib]
        self._test = {}
        self._fit()
        self._cal = None

    # ---- empirical futures from the training vehicles ----------------------
    @staticmethod
    def features(x, y, ux, uy, v):
        return (x / 25.0, y / 25.0, 2.0 * ux, 2.0 * uy, v / 2.5)

    def _fit(self):
        hz = self.cfg.mob_horizon_s
        per = {}
        for tr in self.train:
            t = max(tr.t[0], 0.0)
            while t < tr.t_end - hz:
                st = tr.state_at(t)
                th, d = tr.next_ho(t)
                h = th - t if th - t <= hz else math.inf
                per.setdefault(st.cell, []).append(self.features(st.x, st.y, st.ux, st.uy, st.v) +
                                                   (h, -1 if (d is None or h == math.inf) else d))
                t += 2.0
        self.db = {}
        for c, rows in per.items():
            a = np.array(rows, dtype=float)
            self.db[c] = (a[:, :5].copy(), a[:, 5].copy(), a[:, 6].astype(int))

    def test_traj(self, k):
        if k not in self._test:
            self._test[k] = TraceTrajectory(self, self.raw[self.ids_test[k]], self.cfg.trace_t0)
        return self._test[k]

    def agent_trajs(self, n_users, seed):
        n = len(self.ids_test)
        perm = list(range(n))
        random.Random(seed * 7919 + 3).shuffle(perm)
        if n_users > n:
            print(f"WARNING: only {n} test vehicles for {n_users} agents; some agents share a trajectory")
        return [self.test_traj(perm[u % n]) for u in range(n_users)]


def get_world(cfg):
    key = (os.path.abspath(cfg.trace_file), cfg.cell_size, cfg.trace_ho_hyst_m, cfg.trace_t0, cfg.mob_horizon_s)
    w = _WORLDS.get(key)
    if w is None:
        w = TraceWorld(cfg)
        _WORLDS[key] = w
    return w


class TracePredictor(MobilityPredictor):
    def __init__(self, world, cfg, rng):
        self.world = world
        self.geo = world.geo
        self.cfg = cfg
        self.rng = rng
        self.horizon = cfg.mob_horizon_s
        self.cal = None
        self.v_max = world.v_max
        self.hyst = cfg.trace_ho_hyst_m
        self.n_calls = 0

    def predict(self, st, n=None):
        self.n_calls += 1
        m = n or self.cfg.mob_rollouts
        entry = self.world.db.get(st.cell)
        if entry is None:
            samples = [(math.inf, None)] * m
        else:
            F, H, D = entry
            q = np.array(self.world.features(st.x, st.y, st.ux, st.uy, st.v))
            d2 = ((F - q) ** 2).sum(axis=1)
            k = min(m, len(d2))
            idx = np.argpartition(d2, k - 1)[:k] if k < len(d2) else np.arange(len(d2))
            samples = [(float(H[i]), None if D[i] < 0 else int(D[i])) for i in idx]
            while len(samples) < m:                       # very sparse cell: repeat
                samples.append(samples[len(samples) % k])
        return MobPrediction(samples, self.cal, self.cfg.conformal_alpha, self.horizon)

    def min_ho_time(self, st):
        return max(0.0, self.geo.dist_to_boundary(st.x, st.y) - self.hyst) / self.v_max

    def _draw(self, trajs, rng, n):
        out = []
        for _ in range(n):
            tr = rng.choice(trajs)
            t = rng.uniform(max(tr.t[0], 0.0), max(tr.t[0], tr.t_end - self.horizon))
            out.append((tr, t))
        return out

    def calibrate(self, seed, n_samples):
        rng = random.Random(seed)
        nb = len(BUCKETS) + 1
        sd, stt = [[] for _ in range(nb)], [[] for _ in range(nb)]
        self.cal = None
        a = self.cfg.conformal_alpha
        for tr, t in self._draw(self.world.calib, rng, n_samples):
            pr = self.predict(tr.state_at(t))
            y, d = self._truth(tr, t)
            b = bucket_of(pr.Hmed)
            sd[b].append(1.0 - pr.p.get(d, 0.0))
            lo, hi = _q(pr.H, a / 2), _q(pr.H, 1 - a / 2)
            stt[b].append(max(lo - y, y - hi))
        self.cal = {"q_dest": [conformal_quantile(x, a) if x else 1.0 for x in sd],
                    "q_time": [conformal_quantile(x, a) if x else self.horizon for x in stt],
                    "n_per_bucket": [len(x) for x in sd]}
        return self.cal

    def coverage(self, seed, n_samples):
        """Empirical coverage on the test vehicles (never used for fitting or calibration)."""
        rng = random.Random(seed)
        trajs = [self.world.test_traj(k) for k in range(len(self.world.ids_test))]
        nb = len(BUCKETS) + 1
        cd, ct, size, cnt = [0] * nb, [0] * nb, [0.0] * nb, [0] * nb
        for tr, t in self._draw(trajs, rng, n_samples):
            pr = self.predict(tr.state_at(t))
            y, d = self._truth(tr, t)
            b = bucket_of(pr.Hmed)
            cnt[b] += 1
            cd[b] += d in pr.D
            ct[b] += pr.Hl <= y <= pr.Hh
            size[b] += len(pr.D)
        tot = sum(cnt)
        overall = (sum(cd) / tot, sum(ct) / tot, sum(size) / tot)
        per = [(cnt[b], cd[b] / cnt[b], ct[b] / cnt[b], size[b] / cnt[b]) if cnt[b] else (0,) for b in range(nb)]
        return overall, per
