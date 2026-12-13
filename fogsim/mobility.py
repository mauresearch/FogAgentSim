"""Manhattan-grid vehicular mobility and fog-cell geometry.

Vehicles drive block by block on a street grid. At every intersection they
may stop (traffic light) and then go straight / left / right. Fog node cells
are squares; streets are offset so no street lies on a cell boundary, hence a
handover (HO) happens at an exact, computable instant inside a block.
Trajectories are generated once per user and are identical for every policy
(common random numbers).
"""
import bisect
import math
import random

DX = (1, 0, -1, 0)   # headings: 0=E, 1=N, 2=W, 3=S
DY = (0, 1, 0, -1)


class Geometry:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cs = cfg.cell_size
        self.nx, self.ny = cfg.grid_nx, cfg.grid_ny
        self.W = self.nx * self.cs
        self.H = self.ny * self.cs
        sp, off = cfg.street_spacing, cfg.street_offset
        self.sp, self.off = sp, off
        self.nsx = int(math.floor((self.W - 2 * off) / sp + 1e-9)) + 1
        self.nsy = int(math.floor((self.H - 2 * off) / sp + 1e-9)) + 1
        self.n_nodes = self.nx * self.ny
        probs = (cfg.p_straight, cfg.p_left, cfg.p_right)
        self.turn_p = probs

    def coord(self, i, j):
        return self.off + i * self.sp, self.off + j * self.sp

    def cell_of(self, x, y):
        cx = min(max(int(x // self.cs), 0), self.nx - 1)
        cy = min(max(int(y // self.cs), 0), self.ny - 1)
        return cx + self.nx * cy

    def node_xy(self, n):
        return n % self.nx, n // self.nx

    def hops(self, a, b):
        if a is None or b is None:
            return 0
        ax, ay = a % self.nx, a // self.nx
        bx, by = b % self.nx, b // self.nx
        return abs(ax - bx) + abs(ay - by)

    def route(self, a, b):
        """XY routing: list of directed links (u, v)."""
        links = []
        x, y = self.node_xy(a)
        bx, by = self.node_xy(b)
        cur = a
        while x != bx:
            x += 1 if bx > x else -1
            nxt = x + self.nx * y
            links.append((cur, nxt))
            cur = nxt
        while y != by:
            y += 1 if by > y else -1
            nxt = x + self.nx * y
            links.append((cur, nxt))
            cur = nxt
        return links

    def valid(self, i, j):
        return 0 <= i < self.nsx and 0 <= j < self.nsy

    def choose_dir(self, i, j, h, rng):
        opts = []
        for d, p in ((h, self.turn_p[0]), ((h + 1) % 4, self.turn_p[1]), ((h + 3) % 4, self.turn_p[2])):
            if p > 0 and self.valid(i + DX[d], j + DY[d]):
                opts.append((d, p))
        if not opts:
            return (h + 2) % 4
        tot = sum(p for _, p in opts)
        r = rng.random() * tot
        acc = 0.0
        for d, p in opts:
            acc += p
            if r <= acc:
                return d
        return opts[-1][0]

    def crossing(self, x0, y0, x1, y1):
        """If the straight block (x0,y0)->(x1,y1) crosses a cell boundary,
        return (distance from start to boundary, new cell); else None."""
        c0 = self.cell_of(x0, y0)
        c1 = self.cell_of(x1, y1)
        if c0 == c1:
            return None
        cs = self.cs
        if x0 != x1:
            b = cs * max(int(x0 // cs), int(x1 // cs))
            return abs(b - x0), c1
        b = cs * max(int(y0 // cs), int(y1 // cs))
        return abs(b - y0), c1

    def dist_to_boundary(self, x, y):
        """Distance to the nearest *inner* cell boundary (lower bound on travel to a HO)."""
        best = math.inf
        for k in range(1, self.nx):
            best = min(best, abs(x - k * self.cs))
        for k in range(1, self.ny):
            best = min(best, abs(y - k * self.cs))
        return best


class VehState:
    __slots__ = ("x", "y", "h", "moving", "v", "rem", "i", "j", "stop_elapsed", "vref", "cell")

    def __init__(self, x, y, h, moving, v, rem, i, j, stop_elapsed, vref, cell):
        self.x, self.y, self.h, self.moving, self.v = x, y, h, moving, v
        self.rem, self.i, self.j = rem, i, j
        self.stop_elapsed, self.vref, self.cell = stop_elapsed, vref, cell


class Trajectory:
    def __init__(self, geo, cfg, rng, horizon):
        self.geo = geo
        t0, t1, x0, y0, x1, y1, hh, vv, vr, ii, jj = ([] for _ in range(11))
        i = rng.randrange(geo.nsx)
        j = rng.randrange(geo.nsy)
        h = rng.randrange(4)
        vu = max(cfg.speed_min, rng.gauss(cfg.speed_mean, cfg.speed_sd))
        self.v_user = vu
        vref = vu
        t = 0.0
        self.ho_t, self.ho_from, self.ho_to = [], [], []
        x, y = geo.coord(i, j)
        self.start_node = geo.cell_of(x, y)
        jit = cfg.block_speed_jitter
        while t < horizon:
            x, y = geo.coord(i, j)
            if rng.random() < cfg.p_stop:
                d = rng.uniform(cfg.stop_min, cfg.stop_max)
                for L, val in ((t0, t), (t1, t + d), (x0, x), (y0, y), (x1, x), (y1, y),
                               (hh, h), (vv, 0.0), (vr, vref), (ii, i), (jj, j)):
                    L.append(val)
                t += d
            h = geo.choose_dir(i, j, h, rng)
            ni, nj = i + DX[h], j + DY[h]
            v = vu * rng.uniform(1 - jit, 1 + jit)
            dt = geo.sp / v
            ex, ey = geo.coord(ni, nj)
            for L, val in ((t0, t), (t1, t + dt), (x0, x), (y0, y), (x1, ex), (y1, ey),
                           (hh, h), (vv, v), (vr, v), (ii, ni), (jj, nj)):
                L.append(val)
            cr = geo.crossing(x, y, ex, ey)
            if cr is not None:
                dist, newc = cr
                self.ho_t.append(t + dist / v)
                self.ho_from.append(geo.cell_of(x, y))
                self.ho_to.append(newc)
            vref = v
            t += dt
            i, j = ni, nj
        self.t0, self.t1, self.x0, self.y0, self.x1, self.y1 = t0, t1, x0, y0, x1, y1
        self.hh, self.vv, self.vr, self.ii, self.jj = hh, vv, vr, ii, jj

    def node_at(self, t):
        k = bisect.bisect_right(self.ho_t, t)
        return self.start_node if k == 0 else self.ho_to[k - 1]

    def next_ho(self, t):
        k = bisect.bisect_right(self.ho_t, t)
        if k < len(self.ho_t):
            return self.ho_t[k], self.ho_to[k]
        return math.inf, None

    def state_at(self, t):
        k = max(0, bisect.bisect_right(self.t0, t) - 1)
        geo = self.geo
        if self.vv[k] > 0:
            dur = self.t1[k] - self.t0[k]
            frac = min(max((t - self.t0[k]) / dur, 0.0), 1.0)
            x = self.x0[k] + (self.x1[k] - self.x0[k]) * frac
            y = self.y0[k] + (self.y1[k] - self.y0[k]) * frac
            return VehState(x, y, self.hh[k], True, self.vv[k], geo.sp * (1 - frac),
                            self.ii[k], self.jj[k], 0.0, self.vv[k], geo.cell_of(x, y))
        x, y = self.x0[k], self.y0[k]
        return VehState(x, y, self.hh[k], False, 0.0, 0.0, self.ii[k], self.jj[k],
                        t - self.t0[k], self.vr[k], geo.cell_of(x, y))


def make_trajectories(cfg, geo, n, seed, horizon):
    out = []
    for u in range(n):
        rng = random.Random(seed * 1_000_003 + u * 7919 + 11)
        out.append(Trajectory(geo, cfg, rng, horizon))
    return out
