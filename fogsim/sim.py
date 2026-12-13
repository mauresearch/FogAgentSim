"""Core simulator: fog nodes, KV-cache copies, memory tiers, replication and
agent task execution. Policies (policies.py) only decide *when / where* to
create KV replicas, how to recover state, and what to evict; all physical
costs are computed here identically for every policy.

KV-state model
--------------
* KV cache is append-only: a copy holding the first m tokens of the context
  is a valid prefix. A node can "complete" a stale copy by
    - transfer : receiving missing KV bytes over the backhaul (fluid, shared),
    - prefill  : recomputing missing tokens on its own GPU (fluid, shared),
    - hybrid   : both in parallel on a split chosen like ctHO (equal finish time).
* Each node has a GPU KV pool and a CPU (host DRAM) pool. A step can only run
  when the agent's copy is fully in GPU (CPU copies are reloaded over PCIe).
  Eviction GPU->CPU is assumed overlapped (no stall); CPU-full -> drop.
* When a step starts on node n, copies of that agent on other nodes are freed
  and in-flight replications are cancelled.
"""
import dataclasses
import math
import random
from collections import deque

from .engine import Engine, FluidSystem
from .mobility import Geometry, make_trajectories
from .predictors import MobilityPredictor, ToolPredictor
from .workload import Workload

GB = 1e9


class Copy:
    __slots__ = ("agent", "node", "tokens", "alloc", "tier", "last_used", "pinned_until",
                 "locked", "waiting", "replica_bytes", "used", "p_hint", "next_use")

    def __init__(self, agent, node):
        self.agent = agent
        self.node = node
        self.tokens = 0
        self.alloc = 0.0
        self.tier = None          # 'gpu' | 'cpu' | 'loading' | None (not placed)
        self.last_used = 0.0
        self.pinned_until = -1.0
        self.locked = False       # running a step / being written by a replication / loading
        self.waiting = False      # queued for GPU admission: may be offloaded to CPU, never dropped
        self.replica_bytes = 0.0  # backhaul bytes spent creating this copy
        self.used = False         # did a step later run on this copy?
        self.p_hint = 1.0         # policy hint: probability this replica is needed
        self.next_use = 0.0       # policy hint: predicted next-use time


class Memory:
    def __init__(self, sim, node):
        self.sim = sim
        self.node = node
        self.gcap = sim.cfg.gpu_kv_gb * GB
        self.ccap = sim.cfg.cpu_kv_gb * GB
        self.gused = 0.0
        self.cused = 0.0
        self.copies = {}   # insertion-ordered set: deterministic iteration (ties in eviction scores)
        self.waitq = deque()
        self._in_retry = False
        self.peak_g = 0.0

    def gfree(self):
        return self.gcap - self.gused

    def cfree(self):
        return self.ccap - self.cused

    def _track(self):
        if self.gused > self.peak_g:
            self.peak_g = self.gused

    def place(self, c, nbytes, allow_evict=False, force=False, proactive=False):
        """Allocate a new copy. GPU if room (optionally evicting), else CPU.
        Proactive replicas never take GPU space someone is queued for: if the admission queue
        is non-empty they are staged in host memory and reloaded over PCIe at resume."""
        gpu_ok = self.gfree() >= nbytes and not (proactive and self.sim.cfg.stage_replicas_in_cpu
                                                 and self.waitq)
        if gpu_ok or (allow_evict and self._make_room(nbytes, exclude=c)):
            c.tier = "gpu"
            self.gused += nbytes
        elif self._make_cpu_room(nbytes):
            c.tier = "cpu"
            self.cused += nbytes
        elif force:
            c.tier = "cpu"
            self.cused += nbytes
            self.sim.stats["overcommit"] += 1
        else:
            return False
        c.alloc = nbytes
        self.copies[c] = None
        self._track()
        return True

    def grow(self, c, extra, allow_evict=False):
        if extra <= 0:
            return
        if c.tier in ("gpu", "loading"):
            if self.gfree() < extra and not (allow_evict and self._make_room(extra, exclude=c)):
                if c.tier == "gpu" and not c.locked:
                    # relocate whole copy to CPU and grow there
                    self.gused -= c.alloc
                    if not self._make_cpu_room(c.alloc + extra):
                        self.sim.stats["overcommit"] += 1
                    self.cused += c.alloc
                    c.tier = "cpu"
                    self.cused += extra
                    c.alloc += extra
                    return
                self.sim.stats["overcommit"] += 1
            self.gused += extra
        else:
            if not self._make_cpu_room(extra):
                self.sim.stats["overcommit"] += 1
            self.cused += extra
        c.alloc += extra
        self._track()

    def shrink_to(self, c, nbytes):
        d = c.alloc - nbytes
        if d <= 0:
            return
        if c.tier in ("gpu", "loading"):
            self.gused -= d
        elif c.tier == "cpu":
            self.cused -= d
        c.alloc = nbytes
        self.retry()

    def release(self, c, retry=True):
        if c in self.copies:
            del self.copies[c]
            if c.tier in ("gpu", "loading"):
                self.gused -= c.alloc
            elif c.tier == "cpu":
                self.cused -= c.alloc
        c.tier = None
        c.alloc = 0.0
        if retry:
            self.retry()

    # ---- eviction --------------------------------------------------------
    def _make_room(self, need, exclude=None):
        while self.gfree() < need:
            v = self._victim("gpu", exclude)
            if v is None:
                return False
            self._evict(v)
        return True

    def _make_cpu_room(self, need):
        while self.cfree() < need:
            v = self._victim("cpu", None)
            if v is None:
                return False
            self._drop(v)
        return True

    def _victim(self, tier, exclude):
        now = self.sim.eng.now
        pol = self.sim.policy
        best, bs = None, -math.inf
        for c in self.copies:
            if c.tier != tier or c.locked or c is exclude:
                continue
            if tier == "cpu" and c.waiting:
                continue
            if tier == "gpu" and c.pinned_until > now:
                continue
            s = pol.evict_score(c)
            if s > bs:
                best, bs = c, s
        return best

    def _evict(self, c):
        if self._make_cpu_room(c.alloc):
            self.gused -= c.alloc
            self.cused += c.alloc
            c.tier = "cpu"
            self.sim.stats["offload_bytes"] += c.alloc
        else:
            self._drop(c)

    def offload(self, c):
        """Voluntary GPU->CPU offload requested by a policy (e.g. MORI)."""
        if c.tier == "gpu" and not c.locked and self.cfree() >= c.alloc:
            self._evict(c)
            self.retry()

    def _drop(self, c):
        self.sim.stats["drops"] += 1
        self.release(c, retry=False)
        self.sim.on_copy_dropped(c)

    # ---- admission (a step needs its copy in GPU + room to grow) ---------
    def acquire(self, c, extra, cb):
        c.waiting = True
        self.waitq.append((c, extra, cb, self.sim.eng.now))
        self.retry()

    def retry(self):
        if self._in_retry:
            return
        self._in_retry = True
        try:
            while self.waitq:
                c, extra, cb, t0 = self.waitq[0]
                need = extra + (c.alloc if c.tier == "cpu" else 0.0)
                if self.gfree() < need and not self._make_room(need, exclude=c):
                    if not (self._all_idle_gone(c) and need > self.gfree()):
                        break
                    # nothing left to evict and the request alone exceeds the pool:
                    # admit with overcommit (counted) instead of deadlocking
                    self.sim.stats["overcommit"] += 1
                self.waitq.popleft()
                c.waiting = False
                c.locked = True
                self.sim.stats["mem_wait_s"] += self.sim.eng.now - t0
                if c.tier == "cpu":
                    self.cused -= c.alloc
                    self.gused += c.alloc
                    c.tier = "loading"
                    nbytes = c.alloc
                    self.gused += extra
                    c.alloc += extra
                    self._track()
                    self.sim.stats["pcie_bytes"] += nbytes
                    self.node.pcie.add(nbytes, ("pcie",), on_done=lambda c=c, cb=cb: self._loaded(c, cb))
                else:
                    self.gused += extra
                    c.alloc += extra
                    self._track()
                    self.sim.eng.after(0.0, cb)
        finally:
            self._in_retry = False

    def _all_idle_gone(self, exclude):
        """True if no GPU-resident copy could still be freed by someone finishing."""
        for c in self.copies:
            if c is not exclude and c.tier in ("gpu", "loading"):
                return False
        return True

    def _loaded(self, c, cb):
        if c.tier == "loading":
            c.tier = "gpu"
        cb()


class Node:
    def __init__(self, sim, nid):
        self.id = nid
        self.gpu = FluidSystem(sim.eng, {"gpu": 1.0})
        self.pcie = FluidSystem(sim.eng, {"pcie": sim.cfg.pcie_gbps * 1e9 / 8})
        self.mem = Memory(sim, self)


class ReplicaJob:
    __slots__ = ("agent", "dest", "target", "copy", "flows", "pending", "waiters", "purpose",
                 "tail", "net_bytes", "cancelled", "t_start", "src", "resync")

    def __init__(self, agent, dest, target, copy, purpose):
        self.resync = False
        self.agent = agent
        self.dest = dest
        self.target = target
        self.copy = copy
        self.flows = []
        self.pending = 0
        self.waiters = []
        self.purpose = purpose
        self.tail = 0
        self.net_bytes = 0.0
        self.cancelled = False
        self.t_start = 0.0
        self.src = None


class Agent:
    def __init__(self, uid, traj, wl):
        self.uid = uid
        self.traj = traj
        self.wl = wl
        self.attached = traj.start_node
        self.phase = "think"
        self.sess = None
        self.step_i = 0
        self.ctx = 0
        self.copies = {}
        self.jobs = {}
        self.primary = None
        self.tool_seq = 0
        self.tool_start = 0.0
        self.tool_end_time = 0.0
        self.tool_pred = (0.0, 0.0, 0.0)
        self.tool_samples = []
        self.t_req = 0.0
        self.t_state = 0.0
        self.sess_start = 0.0
        self.sess_stall = 0.0
        self.sess_moved = 0
        self.sess_moved_stall = 0.0
        self.done = False
        self.pol = {}   # per-agent scratch space for policies


class Simulator:
    def __init__(self, cfg, policy_cls, calib=None, trajs=None):
        self.eng = Engine()
        horizon = cfg.sim_time + cfg.drain_time + 600
        world = None
        if cfg.mobility == "trace":
            from .tracemob import get_world
            world = get_world(cfg)
            cfg = dataclasses.replace(cfg, grid_nx=world.cfg.grid_nx, grid_ny=world.cfg.grid_ny)  # grid from the map
            self.geo = world.geo
            self.trajs = trajs if trajs is not None else world.agent_trajs(cfg.n_users, cfg.seed)
        else:
            self.geo = Geometry(cfg)
            self.trajs = trajs if trajs is not None else make_trajectories(cfg, self.geo, cfg.n_users, cfg.seed, horizon)
        self.cfg = cfg
        self.nodes = [Node(self, n) for n in range(self.geo.n_nodes)]
        caps = {}
        bw = cfg.backhaul_gbps * 1e9 / 8
        for n in range(self.geo.n_nodes):
            x, y = self.geo.node_xy(n)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < self.geo.nx and 0 <= yy < self.geo.ny:
                    caps[(n, xx + self.geo.nx * yy)] = bw
        self.net = FluidSystem(self.eng, caps)
        self.link_bw = bw
        if world is not None:
            from .tracemob import TracePredictor
            self.mobpred = TracePredictor(world, cfg, random.Random(cfg.seed * 13 + 5))
        else:
            self.mobpred = MobilityPredictor(self.geo, cfg, random.Random(cfg.seed * 13 + 5))
        if calib is not None:
            self.mobpred.cal = calib
        self.toolpred = ToolPredictor(cfg, cfg.seed + 424242)
        self.agents = [Agent(u, self.trajs[u], Workload(cfg, u)) for u in range(cfg.n_users)]
        self.stats = {k: 0.0 for k in (
            "net_bytes", "byte_hops", "wasted_bytes", "replica_prefill_tokens", "recovery_prefill_tokens",
            "pcie_bytes", "offload_bytes", "drops", "overcommit", "mem_wait_s", "recoveries",
            "proactive_jobs", "ho", "ho_tool", "ho_llm", "ho_resume", "lost_state",
            "ep_n", "ep_cov_dest", "ep_cov_time", "ep_pruned", "ep_pruned_miss", "steps", "path_delay_s")}
        self.sessions = []   # (start, jct, total_stall, n_steps)
        self.resume_stalls = []
        self.moved_stalls = []   # resumes whose node changed (handover-affected)
        self.moved_state_wait = []
        self.moved_mem_wait = []
        self.policy = policy_cls(self)

    # ------------------------------------------------------------------ run
    def run(self):
        cfg = self.cfg
        for a in self.agents:
            for t, f, to in zip(a.traj.ho_t, a.traj.ho_from, a.traj.ho_to):
                self.eng.at(t, self._ho, a, f, to)
            self.eng.at(a.wl.think_time() * 0.5, self.start_session, a)
        self.n_active = len(self.agents)
        self.eng.run(until=cfg.sim_time + cfg.drain_time)
        return self.summary()

    # ------------------------------------------------------- helper: costs
    def kvb(self, tokens):
        return tokens * self.cfg.kv_bytes_per_token

    def prefill_work(self, tokens, offset=0):
        """GPU-seconds to prefill `tokens` tokens on top of `offset` cached ones:
        p = x/tps + c*((o+x)^2 - o^2) + b. With c = 0 (default) this is ctHO's linear model a*L + b;
        c > 0 adds the quadratic attention cost measured on the testbed."""
        q = self.cfg.prefill_quad_s
        w = tokens / self.cfg.prefill_tps + self.cfg.prefill_overhead_s
        if q:
            w += q * ((offset + tokens) ** 2 - offset ** 2)
        return w

    def hybrid_split(self, T, have, rt):
        """Tokens to prefill (positions have..have+x) so that prefill and transfer of T tokens finish together."""
        rp = self.cfg.prefill_tps
        q = self.cfg.prefill_quad_s
        if not q:
            return int(round(T * rp / (rp + rt)))
        B = 1.0 / rp + 2 * q * have + 1.0 / rt
        x = (-B + math.sqrt(B * B + 4 * q * T / rt)) / (2 * q)
        return int(round(min(max(x, 0.0), T)))

    def est_transfer_time(self, tokens, src, dst):
        if src is None or src == dst:
            return 0.0
        return self.kvb(tokens) / self.link_bw + self.geo.hops(src, dst) * self.cfg.hop_latency_s

    def effective_bw(self, src, dst):
        """Bandwidth a *new* flow src->dst would get now: fair share on the bottleneck link
        (capacity / (active flows + 1)). ctHO schedules the backhaul rate per UE, so all
        hybrid-split users plan with the rate they will actually receive."""
        if src is None or src == dst:
            return self.link_bw
        if not self.cfg.contention_aware_split:
            return self.link_bw
        links = self.geo.route(src, dst)
        cnt = {l: 0 for l in links}
        for f in self.net.flows:
            for r in f.res:
                if r in cnt:
                    cnt[r] += 1
        return min(self.net.capacity[l] / (cnt[l] + 1) for l in links)

    def est_hybrid_time(self, tokens, src, dst):
        if src is None:
            return self.prefill_work(tokens)
        rp = self.cfg.prefill_tps
        rt = self.effective_bw(src, dst) / self.cfg.kv_bytes_per_token
        extra = self.cfg.prefill_overhead_s + self.geo.hops(src, dst) * self.cfg.hop_latency_s
        if not self.cfg.prefill_quad_s:
            return tokens / (rp + rt) + extra
        x = self.hybrid_split(tokens, 0, rt)
        return (tokens - x) / rt + extra

    def transfer(self, src, dst, nbytes, cb):
        links = self.geo.route(src, dst)
        h = len(links)
        self.stats["net_bytes"] += nbytes
        self.stats["byte_hops"] += nbytes * h
        lat = h * self.cfg.hop_latency_s

        def done():
            self.eng.after(lat, cb)
        cap = self.cfg.kv_serialize_GBps * 1e9 if self.cfg.kv_serialize_GBps > 0 else math.inf
        return self.net.add(nbytes, links, cap=cap, on_done=done, tag="xfer")

    # ------------------------------------------------- replication engine
    def best_source(self, a, exclude):
        src, stok = None, 0
        for n, c in a.copies.items():
            if n != exclude and c.tier is not None and c.tokens > stok:
                src, stok = n, c.tokens
        return src, stok

    def start_replica(self, a, dest, method, purpose, on_done=None, allow_evict=False, p_hint=1.0):
        """Bring the copy of agent a on node dest up to the current context."""
        if dest in a.jobs:
            job = a.jobs[dest]
            if on_done is not None:
                job.waiters.append(on_done)
            return job
        cfg = self.cfg
        c = a.copies.get(dest)
        have = c.tokens if c is not None else 0
        target = a.ctx
        if have >= target:
            if on_done is not None:
                self.eng.after(0.0, on_done)
            return None
        mem = self.nodes[dest].mem
        need = self.kvb(target - have)
        if c is None:
            c = Copy(a, dest)
            ok = mem.place(c, self.kvb(target), allow_evict=allow_evict, force=(purpose == "recovery"),
                           proactive=(purpose != "recovery"))
            if not ok:
                return None
            a.copies[dest] = c
        else:
            mem.grow(c, need, allow_evict=allow_evict)
        c.p_hint = p_hint
        c.locked = True
        job = ReplicaJob(a, dest, target, c, purpose)
        job.t_start = self.eng.now
        if on_done is not None:
            job.waiters.append(on_done)
        a.jobs[dest] = job
        if purpose != "recovery":
            self.stats["proactive_jobs"] += 1

        src, stok = self.best_source(a, dest)
        job.src = src
        transferable = max(0, min(stok, target) - have) if src is not None else 0
        tail = (target - have) - transferable
        if method == "prefill" or src is None:
            x, xfer, tail = target - have, 0, 0
        elif method == "transfer":
            x, xfer = 0, transferable
        else:  # hybrid (ctHO-style split: both parts finish together)
            rt = self.effective_bw(src, dest) / cfg.kv_bytes_per_token
            x = self.hybrid_split(transferable, have, rt)
            xfer = transferable - x
        job.tail = tail
        node = self.nodes[dest]
        key = "recovery_prefill_tokens" if purpose == "recovery" else "replica_prefill_tokens"
        if x > 0:
            job.pending += 1
            self.stats[key] += x
            job.flows.append((node.gpu, node.gpu.add(self.prefill_work(x, have), ("gpu",),
                                                     on_done=lambda: self._part_done(job))))
        if xfer > 0:
            job.pending += 1
            nb = self.kvb(xfer)
            job.net_bytes += nb
            job.flows.append((self.net, self.transfer(src, dest, nb, lambda: self._part_done(job))))
        if job.pending == 0:
            job.pending = 1
            self.eng.after(0.0, self._part_done, job)
        return job

    def _part_done(self, job):
        if job.cancelled:
            return
        job.pending -= 1
        if job.pending > 0:
            return
        if job.tail > 0:
            node = self.nodes[job.dest]
            key = "recovery_prefill_tokens" if job.purpose == "recovery" else "replica_prefill_tokens"
            self.stats[key] += job.tail
            t = job.tail
            job.tail = 0
            job.pending = 1
            job.flows.append((node.gpu, node.gpu.add(self.prefill_work(t, job.target - t), ("gpu",),
                                                     on_done=lambda: self._part_done(job))))
            return
        a, c = job.agent, job.copy
        c.tokens = max(c.tokens, job.target)
        c.replica_bytes += job.net_bytes
        c.locked = False
        c.last_used = self.eng.now
        if a.jobs.get(job.dest) is job:
            del a.jobs[job.dest]
        self.nodes[job.dest].mem.retry()
        for w in job.waiters:
            w()

    def cancel_job(self, job):
        if job.cancelled:
            return
        job.cancelled = True
        for sysm, f in job.flows:
            sysm.cancel(f)
        a, c = job.agent, job.copy
        if a.jobs.get(job.dest) is job:
            del a.jobs[job.dest]
        c.locked = False
        mem = self.nodes[job.dest].mem
        if c.tokens == 0:
            if not c.used:
                self.stats["wasted_bytes"] += job.net_bytes
            mem.release(c)
            if a.copies.get(job.dest) is c:
                del a.copies[job.dest]
        else:
            self.stats["wasted_bytes"] += job.net_bytes
            mem.shrink_to(c, self.kvb(c.tokens))
        # anyone waiting on this job (e.g. a resume) must not be lost: re-dispatch them
        for w in job.waiters:
            self.eng.after(0.0, w)
        job.waiters = []

    def free_copy(self, c):
        a = c.agent
        if c.replica_bytes > 0 and not c.used:
            self.stats["wasted_bytes"] += c.replica_bytes
        self.nodes[c.node].mem.release(c)
        if a.copies.get(c.node) is c:
            del a.copies[c.node]

    def on_copy_dropped(self, c):
        a = c.agent
        if c.replica_bytes > 0 and not c.used:
            self.stats["wasted_bytes"] += c.replica_bytes
        if a.copies.get(c.node) is c:
            del a.copies[c.node]
            if c.tokens >= a.ctx and not any(cc.tokens >= a.ctx for cc in a.copies.values()):
                self.stats["lost_state"] += 1

    # --------------------------------------------------------- agent logic
    def start_session(self, a):
        if self.eng.now >= self.cfg.sim_time:
            self._agent_done(a)
            return
        a.sess = a.wl.next_session()
        if not a.sess.steps:
            self.eng.after(a.wl.think_time(), self.start_session, a)
            return
        a.sess_start = self.eng.now
        a.sess_stall = 0.0
        a.sess_moved = 0
        a.sess_moved_stall = 0.0
        a.step_i = 0
        a.ctx = 0
        a.primary = None
        a.pol = {}
        self.policy.on_session_start(a)
        self.request_step(a)

    def request_step(self, a):
        a.phase = "resume"
        a.t_req = self.eng.now
        n = self.policy.choose_run_node(a)
        if a.ctx == 0:
            c = a.copies.get(n)
            if c is None:
                c = Copy(a, n)
                self.nodes[n].mem.place(c, 0.0)
                a.copies[n] = c
            self._acquire(a, n)
        else:
            def ready():
                a.t_state = self.eng.now
                self._acquire(a, n)
            self.ensure_state(a, n, ready)

    def ensure_state(self, a, n, cb):
        c = a.copies.get(n)
        if c is not None and c.tokens >= a.ctx and c.tier is not None:
            cb()
            return
        if n in a.jobs:
            a.jobs[n].waiters.append(lambda: self.ensure_state(a, n, cb))
            return
        self.stats["recoveries"] += 1
        job = self.start_replica(a, n, self.policy.recovery, "recovery",
                                 on_done=lambda: self.ensure_state(a, n, cb), allow_evict=True)
        if job is None and (a.copies.get(n) is None or a.copies[n].tokens < a.ctx):
            raise RuntimeError("recovery could not be started")

    def _acquire(self, a, n):
        c = a.copies[n]
        st = a.sess.steps[a.step_i]
        self.nodes[n].mem.acquire(c, self.kvb(st.in_tokens + st.out_tokens), lambda: self._begin(a, n))

    def _begin(self, a, n):
        if n not in a.copies:
            # the copy was dropped while it waited for GPU admission (extreme memory pressure):
            # recover the state again and wait for admission once more
            self.ensure_state(a, n, lambda: self._acquire(a, n))
            return
        now = self.eng.now
        stall = now - a.t_req
        if a.step_i > 0:
            a.sess_stall += stall
            if a.sess_start >= self.cfg.warmup:
                self.resume_stalls.append(stall)
                if n != a.primary:
                    self.moved_stalls.append(stall)
                    a.sess_moved += 1
                    a.sess_moved_stall += stall
                    ts = max(a.t_state, a.t_req)
                    self.moved_state_wait.append(ts - a.t_req)   # waiting for the KV state
                    self.moved_mem_wait.append(now - ts)        # waiting for GPU memory / PCIe reload
        a.phase = "llm"
        a.primary = n
        c = a.copies[n]
        c.used = True
        c.last_used = now
        for m in list(a.jobs):
            if m != n:
                self.cancel_job(a.jobs[m])
        for m, cc in list(a.copies.items()):
            if m != n:
                self.free_copy(cc)
        self.policy.on_step_start(a, n)
        delay = 2 * self.geo.hops(n, a.attached) * self.cfg.hop_latency_s
        if a.sess_start >= self.cfg.warmup:
            self.stats["steps"] += 1
            self.stats["path_delay_s"] += delay        # extra round trip when the step runs away from the user (detour/anchor)
        self.eng.after(delay, self._prefill, a, n)

    def _prefill(self, a, n):
        st = a.sess.steps[a.step_i]
        self.nodes[n].gpu.add(self.prefill_work(st.in_tokens, a.ctx), ("gpu",),
                              on_done=lambda: self._decode(a, n))

    def _decode(self, a, n):
        cfg = self.cfg
        st = a.sess.steps[a.step_i]
        self.nodes[n].gpu.add(st.out_tokens / cfg.decode_agg_tps, ("gpu",),
                              cap=cfg.decode_req_tps / cfg.decode_agg_tps,
                              on_done=lambda: self._end_step(a, n))

    def _end_step(self, a, n):
        cfg = self.cfg
        st = a.sess.steps[a.step_i]
        c = a.copies[n]
        a.ctx += st.in_tokens + st.out_tokens
        c.tokens = a.ctx
        c.locked = False
        c.last_used = self.eng.now
        a.step_i += 1
        self.nodes[n].mem.retry()
        if st.tool is None:
            self.end_session(a)
            return
        tool = st.tool
        if tool.local:
            host = a.attached
            extra = tool.round_trips * 2 * self.geo.hops(n, host) * cfg.hop_latency_s
        else:
            extra = cfg.cloud_rtt_s
        a.phase = "tool"
        a.tool_seq += 1
        a.tool_start = self.eng.now
        a.tool_end_time = self.eng.now + st.tool_dur + extra
        that, lo, hi = self.toolpred.predict(tool, st.tool_dur, st.z)
        a.tool_pred = (that + extra, lo + extra, hi + extra)
        a.tool_samples = [t + extra for t in self.toolpred.predictive_samples(tool, that, self.cfg.mob_rollouts)]
        self.eng.at(a.tool_end_time, self._tool_end, a, a.tool_seq)
        self.policy.on_tool_start(a)

    def _tool_end(self, a, seq):
        if a.tool_seq != seq or a.phase != "tool":
            return
        self.policy.on_tool_end(a)
        self.request_step(a)

    def end_session(self, a):
        now = self.eng.now
        self.t_last_end = max(getattr(self, "t_last_end", 0.0), now)
        if a.sess_start >= self.cfg.warmup:
            self.sessions.append((a.sess_start, now - a.sess_start, a.sess_stall, len(a.sess.steps),
                                  a.sess_moved, a.sess_moved_stall))
        for job in list(a.jobs.values()):
            self.cancel_job(job)
        for c in list(a.copies.values()):
            self.free_copy(c)
        a.copies.clear()
        a.sess = None
        a.primary = None
        a.phase = "think"
        a.ctx = 0
        if now < self.cfg.sim_time:
            self.eng.after(a.wl.think_time(), self.start_session, a)
        else:
            self._agent_done(a)

    def _agent_done(self, a):
        if not a.done:
            a.done = True
            self.n_active -= 1
            if self.n_active == 0:
                self.eng.stopped = True

    def _ho(self, a, frm, to):
        a.attached = to
        if a.sess is None or a.ctx == 0:
            return
        self.stats["ho"] += 1
        key = {"tool": "ho_tool", "llm": "ho_llm"}.get(a.phase, "ho_resume")
        self.stats[key] += 1
        self.policy.on_handover(a, frm, to)

    # -------------------------------------------------------------- output
    def summary(self):
        import statistics as S
        jct = [s[1] for s in self.sessions]
        st = sorted(self.resume_stalls)

        def pct(v, p):
            if not v:
                return math.nan
            return v[min(len(v) - 1, int(math.ceil(p * len(v))) - 1)]
        aff = [x for x in st if x > 1e-3]
        mv = sorted(self.moved_stalls)
        out = {
            "policy": self.policy.name,
            "sessions": len(jct),
            "jct_mean": S.fmean(jct) if jct else math.nan,
            "jct_p95": pct(sorted(jct), 0.95),
            "stall_mean": S.fmean(st) if st else math.nan,
            "stall_p95": pct(st, 0.95),
            "stall_p99": pct(st, 0.99),
            "stall_max": st[-1] if st else math.nan,
            "frac_resume_stalled": len([x for x in st if x > 0.1]) / len(st) if st else math.nan,
            "stall_per_session": S.fmean([s[2] for s in self.sessions]) if self.sessions else math.nan,
            "stall_affected_mean": S.fmean(aff) if aff else 0.0,
            "moved_resumes": len(mv),
            "sit_mean": S.fmean(mv) if mv else math.nan,       # service interruption per migrated resume
            "sit_p50": pct(mv, 0.50),
            "sit_p95": pct(mv, 0.95),
            "sit_p99": pct(mv, 0.99),
            "sit_zero_frac": len([x for x in mv if x <= 1e-3]) / len(mv) if mv else math.nan,
            # user-visible, per task: interruption caused by handovers, and share of tasks that
            # crossed >=1 cell but never noticed it (JCT gain is bounded by this interruption)
            "interrupt_per_task_s": S.fmean([s[5] for s in self.sessions]) if self.sessions else math.nan,
            "tasks_moved_frac": (len([s for s in self.sessions if s[4] > 0]) / len(self.sessions)
                                 if self.sessions else math.nan),
            "moved_tasks_uninterrupted_frac": (
                len([s for s in self.sessions if s[4] > 0 and s[5] <= 1e-3]) /
                max(1, len([s for s in self.sessions if s[4] > 0]))) if self.sessions else math.nan,
            "sit_state_mean": S.fmean(self.moved_state_wait) if mv else math.nan,  # migration part
            "sit_mem_mean": S.fmean(self.moved_mem_wait) if mv else math.nan,      # memory part
            "sit_state_p95": pct(sorted(self.moved_state_wait), 0.95),
            "net_GB": self.stats["net_bytes"] / GB,
            "wasted_GB": self.stats["wasted_bytes"] / GB,
            "byte_hops_GB": self.stats["byte_hops"] / GB,
            "replica_prefill_Mtok": self.stats["replica_prefill_tokens"] / 1e6,
            "recovery_prefill_Mtok": self.stats["recovery_prefill_tokens"] / 1e6,
            "pcie_GB": self.stats["pcie_bytes"] / GB,
            "drops": self.stats["drops"],
            "overcommit": self.stats["overcommit"],
            "mem_wait_s": self.stats["mem_wait_s"],
            "recoveries": self.stats["recoveries"],
            "proactive_jobs": self.stats["proactive_jobs"],
            "ho": self.stats["ho"],
            "ho_in_tool_frac": self.stats["ho_tool"] / self.stats["ho"] if self.stats["ho"] else math.nan,
            "peak_gpu_GB_max": max(n.mem.peak_g for n in self.nodes) / GB,
            "mob_pred_calls": self.mobpred.n_calls,
            "unfinished_agents": sum(1 for a in self.agents if not a.done),
            "events": self.eng.n_events,
            # user-perceptible stalls among migrated resumes
            "sit_gt100_frac": sum(1 for x in mv if x > 0.1) / len(mv) if mv else math.nan,
            "sit_gt500_frac": sum(1 for x in mv if x > 0.5) / len(mv) if mv else math.nan,
            # offered GPU load (prefill + decode work) per node, as a fraction of GPU time
            "gpu_util": sum(getattr(n.gpu, "work_added", 0.0) for n in self.nodes)
            / (getattr(self, "t_last_end", 0.0) * len(self.nodes)) if getattr(self, "t_last_end", 0.0) > 0 else math.nan,
            # TWM: calibration at decision epochs (tool phase) and misses of the pruning rule
            "path_delay_ms_per_step": 1000 * self.stats["path_delay_s"] / self.stats["steps"] if self.stats["steps"] else math.nan,
            "gpu_util_max": max(getattr(n.gpu, "work_added", 0.0) for n in self.nodes) / getattr(self, "t_last_end", 1.0)
            if getattr(self, "t_last_end", 0.0) > 0 else math.nan,
            "ep_n": self.stats["ep_n"],
            "ep_cov_dest": self.stats["ep_cov_dest"] / self.stats["ep_n"] if self.stats["ep_n"] else math.nan,
            "ep_cov_time": self.stats["ep_cov_time"] / self.stats["ep_n"] if self.stats["ep_n"] else math.nan,
            "ep_pruned": self.stats["ep_pruned"],
            "ep_pruned_miss_frac": self.stats["ep_pruned_miss"] / self.stats["ep_pruned"] if self.stats["ep_pruned"] else math.nan,
        }
        return out
