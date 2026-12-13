"""Predictors with split-conformal calibration.

MobilityPredictor
    Model-based Monte-Carlo rollouts of the vehicle from its *current
    observable state only* (position, heading, current speed, whether it is
    stopped). It knows the population mobility model (turn/stop
    probabilities) but not the user's future random choices, and it uses the
    last observed block speed for future blocks (a deliberate model error).
    Outputs: next-handover destination distribution and time quantiles.
    Calibration (on independent trajectories):
      * destination set  : score = 1 - p_hat(true dest)       (split conformal)
      * time interval    : CQR, score = max(lo - y, y - hi)    (Romano et al. 2019)

ToolPredictor
    "noisy" mode: T_hat = T * exp(sigma * z), i.e. a learned predictor (for
    example, one reading the tool-call text) whose log-error has std sigma.
    "type" mode : T_hat = median duration of the tool type (no per-call info).
    Calibration: Mondrian (per tool type) split conformal on log residuals.
"""
import math
import random

from .mobility import DX, DY, Trajectory


def conformal_quantile(scores, alpha):
    s = sorted(scores)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return s[k - 1]


# Mondrian taxonomy: calibrate separately per bucket of the *predicted*
# median time-to-handover (a function of the input only => validity preserved).
BUCKETS = (3.0, 8.0, 20.0, 50.0)


def bucket_of(hmed):
    for k, e in enumerate(BUCKETS):
        if hmed <= e:
            return k
    return len(BUCKETS)


def _q(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return math.nan
    idx = min(n - 1, max(0, int(round(p * (n - 1)))))
    return sorted_vals[idx]


class MobPrediction:
    __slots__ = ("p", "H", "D", "Hl", "Hh", "Hmed", "mode", "samples")

    def __init__(self, samples, cal, alpha, horizon):
        self.samples = samples
        n = len(samples)
        p = {}
        for _, d in samples:
            p[d] = p.get(d, 0.0) + 1.0 / n
        self.p = p
        H = sorted(min(h, horizon) for h, _ in samples)
        self.H = H
        self.Hmed = _q(H, 0.5)
        self.mode = max(p.items(), key=lambda kv: kv[1])[0]
        b = bucket_of(self.Hmed)
        qd = cal["q_dest"][b] if cal else 1.0
        self.D = {d for d, pd in p.items() if 1.0 - pd <= qd}
        qt = cal["q_time"][b] if cal else 0.0
        self.Hl = max(0.0, _q(H, alpha / 2) - qt)
        self.Hh = _q(H, 1 - alpha / 2) + qt

    def prob_before(self, d, t):
        """Monte-Carlo probability that the next HO goes to d and happens within t."""
        n = len(self.samples)
        return sum(1 for h, dd in self.samples if dd == d and h <= t) / n


class MobilityPredictor:
    def __init__(self, geo, cfg, rng):
        self.geo = geo
        self.cfg = cfg
        self.rng = rng
        self.horizon = cfg.mob_horizon_s
        self.cal = None
        self.v_max = (cfg.speed_mean + 4 * cfg.speed_sd) * (1 + cfg.block_speed_jitter)
        self.n_calls = 0

    # ---- rollout of one possible future ---------------------------------
    def _one(self, st, rng):
        geo, cfg, horizon = self.geo, self.cfg, self.horizon
        jit = cfg.block_speed_jitter
        t = 0.0
        h = st.h
        if st.moving:
            ex, ey = geo.coord(st.i, st.j)
            cr = geo.crossing(st.x, st.y, ex, ey)
            if cr is not None:
                return t + cr[0] / st.v, cr[1]
            t += st.rem / st.v
            i, j = st.i, st.j
            skip_stop = False
        else:
            i, j = st.i, st.j
            lo = max(0.0, cfg.stop_min - st.stop_elapsed)
            hi = max(lo, cfg.stop_max - st.stop_elapsed)
            t += rng.uniform(lo, hi)
            skip_stop = True
        vref = st.vref
        while t < horizon:
            if not skip_stop and rng.random() < cfg.p_stop:
                t += rng.uniform(cfg.stop_min, cfg.stop_max)
            skip_stop = False
            h = geo.choose_dir(i, j, h, rng)
            ni, nj = i + DX[h], j + DY[h]
            v = vref * rng.uniform(1 - jit, 1 + jit)
            x0, y0 = geo.coord(i, j)
            x1, y1 = geo.coord(ni, nj)
            cr = geo.crossing(x0, y0, x1, y1)
            if cr is not None:
                return t + cr[0] / v, cr[1]
            t += geo.sp / v
            i, j = ni, nj
        return math.inf, None

    def predict(self, st, n=None):
        self.n_calls += 1
        n = n or self.cfg.mob_rollouts
        samples = [self._one(st, self.rng) for _ in range(n)]
        return MobPrediction(samples, self.cal, self.cfg.conformal_alpha, self.horizon)

    def min_ho_time(self, st):
        """Hard lower bound on time to the next HO (used to skip predictions)."""
        return self.geo.dist_to_boundary(st.x, st.y) / self.v_max

    # ---- calibration ----------------------------------------------------
    def _truth(self, traj, t):
        th, d = traj.next_ho(t)
        if th - t > self.horizon:
            return self.horizon, None
        return th - t, d

    def calibrate(self, seed, n_samples):
        cfg, geo = self.cfg, self.geo
        rng = random.Random(seed)
        T = 1500.0
        trajs = [Trajectory(geo, cfg, random.Random(seed * 31 + k), T + self.horizon + 10)
                 for k in range(max(20, n_samples // 50))]
        nb = len(BUCKETS) + 1
        sd, stt = [[] for _ in range(nb)], [[] for _ in range(nb)]
        self.cal = None
        for _ in range(n_samples):
            tr = rng.choice(trajs)
            t = rng.uniform(0, T)
            st = tr.state_at(t)
            pr = self.predict(st)
            y, d = self._truth(tr, t)
            b = bucket_of(pr.Hmed)
            sd[b].append(1.0 - pr.p.get(d, 0.0))
            a = cfg.conformal_alpha
            lo, hi = _q(pr.H, a / 2), _q(pr.H, 1 - a / 2)
            stt[b].append(max(lo - y, y - hi))
        a = cfg.conformal_alpha
        self.cal = {"q_dest": [conformal_quantile(x, a) if x else 1.0 for x in sd],
                    "q_time": [conformal_quantile(x, a) if x else self.horizon for x in stt],
                    "n_per_bucket": [len(x) for x in sd]}
        return self.cal

    def coverage(self, seed, n_samples):
        """Empirical coverage on fresh trajectories (validation of calibration)."""
        cfg, geo = self.cfg, self.geo
        rng = random.Random(seed)
        T = 1500.0
        trajs = [Trajectory(geo, cfg, random.Random(seed * 37 + k), T + self.horizon + 10)
                 for k in range(max(20, n_samples // 50))]
        nb = len(BUCKETS) + 1
        cd, ct, size, cnt = [0] * nb, [0] * nb, [0.0] * nb, [0] * nb
        for _ in range(n_samples):
            tr = rng.choice(trajs)
            t = rng.uniform(0, T)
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


class ToolPredictor:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        rng = random.Random(seed)
        tools = list(cfg.tools)
        n = cfg.calib_samples
        self.median = {}
        logs = {t.name: [] for t in tools}
        draws = []
        for _ in range(n):
            t = rng.choice(tools)
            T = rng.lognormvariate(math.log(t.median_s), t.sigma)
            z = rng.gauss(0, 1)
            logs[t.name].append(math.log(T))
            draws.append((t, T, z))
        for t in tools:
            L = sorted(logs[t.name])
            self.median[t.name] = math.exp(_q(L, 0.5)) if L else t.median_s
        res = {t.name: [] for t in tools}
        for t, T, z in draws:
            res[t.name].append(math.log(T) - math.log(self._point(t, T, z)))
        a = cfg.conformal_alpha
        self.q = {}
        for name, r in res.items():
            lo = -conformal_quantile([-x for x in r], a / 2)
            hi = conformal_quantile(r, a / 2)
            self.q[name] = (lo, hi)
        # calibration residuals (sorted) = split-conformal predictive distribution per tool type
        self.res = {name: sorted(r) for name, r in res.items()}

    def _point(self, tool, T, z):
        if self.cfg.tool_pred_mode == "type":
            return self.median[tool.name]
        return T * math.exp(self.cfg.tool_pred_sigma * z)

    def predictive_samples(self, tool, that, m):
        """m evenly spaced quantiles of the conformal predictive distribution T_hat*exp(r)."""
        r = self.res[tool.name]
        n = len(r)
        return [that * math.exp(r[min(n - 1, int((k + 0.5) / m * n))]) for k in range(m)]

    def predict(self, tool, T, z):
        that = self._point(tool, T, z)
        lo, hi = self.q[tool.name]
        return that, that * math.exp(lo), that * math.exp(hi)
