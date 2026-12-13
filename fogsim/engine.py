"""Discrete-event engine and max-min fair fluid resource sharing.

FluidSystem models any set of shared resources (GPU compute, backhaul links,
PCIe) where concurrent jobs share capacity. Rates are the max-min fair
allocation computed by progressive filling, with optional per-flow rate caps
(e.g. one request cannot decode faster than its single-stream speed).
Every time a flow starts, finishes or is cancelled, all rates are recomputed
and the next completion is rescheduled exactly (no time stepping).
"""
import heapq
import itertools
import math


class Engine:
    def __init__(self):
        self.now = 0.0
        self._q = []
        self._c = itertools.count()
        self.stopped = False
        self.n_events = 0

    def at(self, t, fn, *args):
        heapq.heappush(self._q, (t if t > self.now else self.now, next(self._c), fn, args))

    def after(self, dt, fn, *args):
        self.at(self.now + (dt if dt > 0 else 0.0), fn, *args)

    def run(self, until=math.inf):
        q = self._q
        while q and not self.stopped:
            item = heapq.heappop(q)
            if item[0] > until:
                heapq.heappush(q, item)
                break
            self.now = item[0]
            self.n_events += 1
            item[2](*item[3])


class Flow:
    __slots__ = ("work", "remaining", "res", "cap", "rate", "on_done", "alive", "tag")

    def __init__(self, work, res, cap, on_done, tag):
        self.work = work
        self.remaining = work
        self.res = res
        self.cap = cap
        self.rate = 0.0
        self.on_done = on_done
        self.alive = True
        self.tag = tag


class FluidSystem:
    def __init__(self, eng, capacities):
        self.eng = eng
        self.capacity = dict(capacities)
        self.flows = []
        self.last = 0.0
        self.version = 0

    # -- public API --------------------------------------------------------
    def add(self, work, res, cap=math.inf, on_done=None, tag=None):
        self.work_added = getattr(self, "work_added", 0.0) + max(work, 0.0)
        f = Flow(work, tuple(res), cap, on_done, tag)
        if work <= 0:
            f.alive = False
            if on_done is not None:
                self.eng.after(0.0, on_done)
            return f
        self._advance()
        self.flows.append(f)
        self._update()
        return f

    def cancel(self, f):
        if f.alive and f in self.flows:
            self._advance()
            self.flows.remove(f)
            f.alive = False
            self._update()

    def utilization(self, r):
        return sum(f.rate for f in self.flows if r in f.res) / self.capacity[r]

    # -- internals ---------------------------------------------------------
    def _advance(self):
        now = self.eng.now
        dt = now - self.last
        if dt > 0:
            for f in self.flows:
                f.remaining -= f.rate * dt
        self.last = now

    def _allocate(self):
        flows = self.flows
        for f in flows:
            f.rate = 0.0
        resid = dict(self.capacity)
        active = list(flows)
        while active:
            cnt = {}
            for f in active:
                for r in f.res:
                    cnt[r] = cnt.get(r, 0) + 1
            d = math.inf
            for r, n in cnt.items():
                v = resid[r] / n
                if v < d:
                    d = v
            for f in active:
                v = f.cap - f.rate
                if v < d:
                    d = v
            if d < 0:
                d = 0.0
            for f in active:
                f.rate += d
            sat = set()
            for r, n in cnt.items():
                resid[r] -= d * n
                if resid[r] <= 1e-12 * self.capacity[r]:
                    sat.add(r)
            nxt = []
            for f in active:
                if f.cap != math.inf and f.cap - f.rate <= 1e-12 * f.cap:
                    continue
                if any(r in sat for r in f.res):
                    continue
                nxt.append(f)
            if len(nxt) == len(active):
                break
            active = nxt

    def _update(self):
        self._allocate()
        self.version += 1
        best = math.inf
        for f in self.flows:
            if f.rate > 0:
                t = f.remaining / f.rate
                if t < best:
                    best = t
        if best < math.inf:
            self.eng.at(self.eng.now + max(best, 0.0), self._tick, self.version)

    def _tick(self, version):
        if version != self.version:
            return
        self._advance()
        done = [f for f in self.flows
                if f.remaining <= 1e-9 * f.work + 1e-12
                or (f.rate > 0 and f.remaining / f.rate < 1e-9)]
        if not done:
            self._update()
            return
        for f in done:
            self.flows.remove(f)
            f.alive = False
            f.remaining = 0.0
        self._update()
        for f in done:
            if f.on_done is not None:
                f.on_done()
