"""State-management policies.

Baselines are re-implementations of the *mechanism* of each published system
inside our common simulator (not the original code). See README for what is
and is not captured.

  Recompute    : on resume after HO, recompute the whole context at the new node.
  ReactiveKV   : on HO, transfer full KV to the new node (live-migration style).
  ctHO         : on HO, hybrid prefill + KV transfer with equal-finish split
                 (Lee et al., arXiv:2603.28018).
  Pallas       : proactive, mobility-predicted: shortly before the predicted HO,
                 rebuild the prefix at the predicted target by recomputation;
                 the suffix is completed at resume (arXiv:2608.16477). Tool-agnostic.
  Continuum    : tool-aware KV pinning with TTL = predicted tool time on the
                 local node (arXiv:2511.02230); mobility handled reactively.
  MORI         : offloads KV of long tool calls to CPU, keeps short ones
                 (arXiv:2606.00866); mobility handled reactively.
  TWM          : PROPOSED. Uses tool-call idle windows to replicate KV to the
                 conformal set of likely next fog nodes, with a deadline rule,
                 hedging to <=K nodes, a bandwidth-cost gate and a robust
                 fallback when predictions are violated; prediction-ordered eviction.
  TWM-Point    : ablation, point predictions (median/mode) instead of conformal sets.
  Clairvoyant  : knows true tool durations and future handovers (reference).
"""
import dataclasses
import math


class BasePolicy:
    name = "base"
    recovery = "hybrid"

    def __init__(self, sim):
        self.sim = sim
        self.cfg = sim.cfg
        self.geo = sim.geo

    # -- hooks ---------------------------------------------------------------
    def on_session_start(self, a):
        pass

    def on_step_start(self, a, n):
        pass

    def on_tool_start(self, a):
        pass

    def on_tool_end(self, a):
        pass

    def on_handover(self, a, old, new):
        pass

    def choose_run_node(self, a):
        u, p = a.attached, a.primary
        if (p is not None and a.ctx > 0 and p in a.copies
                and self.geo.hops(p, u) <= self.cfg.max_detour_hops):
            return p
        return u

    def evict_score(self, c):
        """Larger = evicted first. Default: LRU (vLLM-like)."""
        return -c.last_used

    # -- helpers -------------------------------------------------------------
    def has_state_at(self, a, n):
        return n in a.jobs or (n in a.copies and a.copies[n].tokens >= a.ctx)

    def ensure_fresh(self, a, tgt, method, purpose, p_hint=1.0):
        """Bring the copy at `tgt` up to the current context. If a replica job toward `tgt` is still
        running for an older context (e.g. started at a handover during decoding), re-sync the missing
        tokens as soon as it finishes instead of leaving them to the resume."""
        sim = self.sim
        job = a.jobs.get(tgt)
        if job is not None:
            if job.target < a.ctx and not getattr(job, "resync", False):
                job.resync = True
                seq = a.tool_seq
                job.waiters.append(lambda: (a.phase == "tool" and a.tool_seq == seq and tgt != a.primary)
                                   and self.ensure_fresh(a, tgt, method, purpose, p_hint))
            return
        c = a.copies.get(tgt)
        if c is not None and c.tokens >= a.ctx:
            return
        sim.start_replica(a, tgt, method, purpose, p_hint=p_hint)

    def tool_window_sync(self, a, seq):
        """Agent-aware reactive rule: during a tool call the context is frozen, so once the resume node
        differs from the primary (user already in another cell) copy the state there now."""
        if a.phase != "tool" or a.tool_seq != seq or a.primary is None:
            return
        tgt = self.resume_node_if_attached(a, a.attached)
        if tgt != a.primary:
            self.ensure_fresh(a, tgt, self.recovery, "reactive")
        self.sim.eng.after(self.cfg.twm_eval_period, self.tool_window_sync, a, seq)

    def resume_node_if_attached(self, a, att):
        """Node the next step would run on if the user is attached to `att` at resume."""
        p = a.primary
        if p is not None and self.geo.hops(p, att) <= self.cfg.max_detour_hops:
            return p
        return att


class Recompute(BasePolicy):
    name = "Recompute"
    recovery = "prefill"


class ReactiveKV(BasePolicy):
    name = "ReactiveKV"
    recovery = "transfer"

    def on_handover(self, a, old, new):
        tgt = self.resume_node_if_attached(a, new)
        if tgt != a.primary and not self.has_state_at(a, tgt):
            self.sim.start_replica(a, tgt, self.recovery, "reactive")


class CtHO(ReactiveKV):
    name = "ctHO"
    recovery = "hybrid"


class CtHOSync(CtHO):
    """ctHO adapted to agents: the reactive hybrid recovery of ctHO, plus completing the copy inside
    the tool window once the user is in another cell (no predictions)."""
    name = "ctHO+Sync"

    def on_tool_start(self, a):
        self.tool_window_sync(a, a.tool_seq)


class Pallas(BasePolicy):
    """Proactive prefix reconstruction at the predicted target before HO."""
    name = "Pallas"
    recovery = "hybrid"

    def tick(self):
        return self.cfg.pallas_tick

    def on_session_start(self, a):
        a.pol["pallas_seq"] = a.pol.get("pallas_seq", 0) + 1
        self.sim.eng.after(self.tick(), self._tick, a, a.pol["pallas_seq"])

    def _tick(self, a, seq):
        if a.sess is None or a.pol.get("pallas_seq") != seq:
            return
        sim, cfg = self.sim, self.cfg
        self.sim.eng.after(self.tick(), self._tick, a, seq)
        if a.ctx == 0 or a.primary is None:
            return
        W = self.sim.prefill_work(a.ctx) * (1 + cfg.pallas_margin) + self.tick()
        st = a.traj.state_at(sim.eng.now)
        if sim.mobpred.min_ho_time(st) > W:
            return
        pr = sim.mobpred.predict(st)
        d = pr.mode
        if d is None or pr.Hmed > W:
            return
        tgt = self.resume_node_if_attached(a, d)
        if tgt == a.primary or self.has_state_at(a, tgt):
            return
        for m, job in list(a.jobs.items()):
            if job.purpose == "pallas" and m != tgt and not job.waiters:
                sim.cancel_job(job)
        sim.start_replica(a, tgt, "prefill", "pallas", p_hint=pr.p.get(d, 0.0))

    def on_handover(self, a, old, new):
        tgt = self.resume_node_if_attached(a, new)
        if tgt != a.primary and not self.has_state_at(a, tgt):
            self.sim.start_replica(a, tgt, "hybrid", "reactive")


class PallasStream(Pallas):
    """Pallas adapted to agents and with its suffix streaming: the prepared copy at the predicted
    target is kept up to date by streaming the KV of every completed step (transfer of the new tokens),
    and, as in ctHO+Sync, the copy is completed in the tool window after a handover."""
    name = "Pallas+Stream"

    def tick(self):
        return self.cfg.twm_eval_period          # same decision period as TWM

    def on_tool_start(self, a):
        for m in list(set(a.copies) | set(a.jobs)):
            if m != a.primary:
                self.ensure_fresh(a, m, "transfer", "pallas")
        self.tool_window_sync(a, a.tool_seq)


class Continuum(ReactiveKV):
    name = "Continuum"

    def on_tool_start(self, a):
        c = a.copies.get(a.primary)
        if c is None:
            return
        that = a.tool_pred[0]
        ttl = min(that, self.cfg.continuum_ttl_cap)
        c.pinned_until = self.sim.eng.now + ttl
        mem = self.sim.nodes[a.primary].mem
        self.sim.eng.at(c.pinned_until + 1e-6, mem.retry)

    def on_step_start(self, a, n):
        c = a.copies.get(n)
        if c is not None:
            c.pinned_until = -1.0


class MORI(ReactiveKV):
    name = "MORI"

    def on_tool_start(self, a):
        if a.tool_pred[0] > self.cfg.mori_offload_thr:
            c = a.copies.get(a.primary)
            if c is not None:
                self.sim.nodes[a.primary].mem.offload(c)


class TWM(BasePolicy):
    """Proposed: Tool-Window Migration with conformal mobility/tool predictions."""
    name = "TWM"
    recovery = "hybrid"
    use_conformal = True
    use_tool_window = True
    compute_aware = True       # transfer-only proactive copies while the destination GPU is congested

    def on_tool_start(self, a):
        if self.use_tool_window:
            self._eval(a, a.tool_seq)
        else:
            self.tool_window_sync(a, a.tool_seq)     # keep the deterministic sync in every variant

    # ---- replica planning: method, recovery time and backhaul bytes ----------------------
    def _plan(self, tokens, src, dst, deadline):
        """Returns (method, tau, bytes). Hybrid = ctHO's equal-finish split; with compute awareness,
        a copy that a plain transfer completes before `deadline` uses the network only while the
        destination GPU has more than twm_gpu_backlog_s of queued prefill work."""
        sim, cfg = self.sim, self.cfg
        a_bw = sim.effective_bw(src, dst)
        lat = sim.geo.hops(src, dst) * cfg.hop_latency_s
        if self.compute_aware:
            g = sim.nodes[dst].gpu
            g._advance()
            backlog = sum(f.remaining for f in g.flows if f.cap == math.inf)
            if backlog >= cfg.twm_gpu_backlog_s:
                t_x = sim.kvb(tokens) / a_bw + lat
                if t_x <= deadline:
                    return "transfer", t_x, sim.kvb(tokens)
        x = sim.hybrid_split(tokens, 0, a_bw / cfg.kv_bytes_per_token)
        return "hybrid", sim.est_hybrid_time(tokens, src, dst), sim.kvb(tokens - x)

    # ---- decode-phase prefetch (idea of Pallas, with conformal sets + cost gate) ----------
    def on_step_start(self, a, n):
        if self.cfg.twm_decode_prefetch:
            a.pol["step_seq"] = a.pol.get("step_seq", 0) + 1
            self._eval_decode(a, a.pol["step_seq"])

    def _eval_decode(self, a, seq):
        sim, cfg = self.sim, self.cfg
        if a.phase != "llm" or a.pol.get("step_seq") != seq or a.primary is None or a.ctx == 0:
            return
        sim.eng.after(cfg.twm_eval_period, self._eval_decode, a, seq)
        s = a.primary
        S = a.ctx                                    # stable prefix (tokens before this step)
        W = sim.prefill_work(S) * (1 + cfg.pallas_margin) + cfg.twm_eval_period
        st = a.traj.state_at(sim.eng.now)
        if sim.mobpred.min_ho_time(st) > W:
            return
        pr = sim.mobpred.predict(st)
        if self.use_conformal:
            if pr.Hl > W:
                return
            cands = [d for d in pr.D if d is not None and d != s]
        else:
            if pr.mode is None or pr.mode == s or pr.Hmed > W:
                return
            cands = [pr.mode]
        scored = []
        for d in cands:
            tgt = self.resume_node_if_attached(a, d)
            if tgt == s or self.has_state_at(a, tgt):
                continue
            method, tau, nbytes = self._plan(S, s, tgt, W)
            p_need = pr.prob_before(d, W)
            # starting now instead of at the HO saves up to min(tau, time to HO) of recovery
            save = sum(min(tau, h) for h, dd in pr.samples if dd == d and h <= W) / len(pr.samples)
            net = save - cfg.twm_lambda_s_per_gb * nbytes / 1e9 * (1.0 - p_need)
            if save > 0 and net >= 0:
                scored.append((net, tgt, p_need, method))
        scored.sort(key=lambda z: -z[0])             # rank by net benefit (Proposition 1)
        budget = cfg.twm_k - len([m for m in a.copies if m != s])
        for net, tgt, p_need, method in scored[:max(budget, 0)]:
            sim.start_replica(a, tgt, method, "twm", p_hint=p_need)

    def _tool_interval(self, a):
        that, lo, hi = a.tool_pred
        if not self.use_conformal:
            lo = hi = that
        return lo, hi

    def _record_prune(self, a, now):
        st = self.sim.stats
        st["ep_pruned"] += 1
        th, d = a.traj.next_ho(now)
        if th < a.tool_end_time and self.resume_node_if_attached(a, d) != a.primary:
            st["ep_pruned_miss"] += 1               # a handover the pruning rule failed to anticipate

    def _record_cover(self, a, now, pr):
        st = self.sim.stats
        th, d = a.traj.next_ho(now)
        h = th - now
        if h > self.sim.mobpred.horizon:
            h, d = self.sim.mobpred.horizon, None
        st["ep_n"] += 1
        st["ep_cov_dest"] += d in pr.D
        st["ep_cov_time"] += pr.Hl <= h <= pr.Hh

    def _eval(self, a, seq):
        sim, cfg = self.sim, self.cfg
        if a.phase != "tool" or a.tool_seq != seq or a.primary is None:
            return
        now = sim.eng.now
        lo, hi = self._tool_interval(a)
        e = now - a.tool_start
        violated = e > hi
        rem_hi = e if violated else hi - e          # doubling fallback when the interval failed
        if self.use_conformal and a.tool_samples:
            cond = [t - e for t in a.tool_samples if t > e]   # conditioned on T > elapsed
            rem_hi = max(cond) if cond else e
        s, u = a.primary, a.attached
        S = a.ctx
        nxt = lambda: sim.eng.after(cfg.twm_eval_period, self._eval, a, seq)  # noqa: E731

        # (A) user already left the primary's cell: complete the state there inside this window
        tgt_now = self.resume_node_if_attached(a, u)
        if tgt_now != s:
            self.ensure_fresh(a, tgt_now, "hybrid", "reactive")
            nxt()
            return

        # (B) user still here: will a HO happen before the tool returns?
        st = a.traj.state_at(now)
        if sim.mobpred.min_ho_time(st) > rem_hi:
            if self.use_conformal:
                self._record_prune(a, now)
            nxt()
            return
        pr = sim.mobpred.predict(st)
        if self.use_conformal:
            self._record_cover(a, now, pr)
            if pr.Hl > rem_hi:                      # calibrated: no HO before resume
                self._record_prune(a, now)
                nxt()
                return
            cands = [d for d in pr.D if d is not None]
            # remaining tool time: conformal predictive distribution conditioned on the time
            # already elapsed (T > e); if every sample is exceeded -> doubling fallback (rem = e)
            rem = [t - e for t in a.tool_samples if t > e] or [max(e, 0.05)]
            m = len(pr.samples)
            Ts = [rem[min(len(rem) - 1, int((k + 0.5) / m * len(rem)))] for k in range(m)]
            sim.mobpred.rng.shuffle(Ts)
            pairs = [(h, d, t) for (h, d), t in zip(pr.samples, Ts)]
        else:
            if pr.mode is None:
                nxt()
                return
            that = max(a.tool_pred[0] - e, 0.05) if not violated else e
            cands = [pr.mode]
            pairs = [(pr.Hmed, pr.mode, that)]
        cands = [d for d in cands if d != s]
        rem_q = sorted(t for _, _, t in pairs)
        deadline = rem_q[int(0.2 * (len(rem_q) - 1))]
        scored = []
        for d in cands:
            tgt = self.resume_node_if_attached(a, d)
            if tgt == s:
                continue
            method, tau, nbytes = self._plan(S, s, tgt, deadline)
            # expected stall saved by starting now vs. the reactive fallback at HO time
            save, hit = 0.0, 0
            for h, dd, t in pairs:
                if dd == d and h < t:
                    hit += 1
                    save += max(0.0, tau - (t - h)) - max(0.0, tau - t)
            n = len(pairs)
            save /= n
            p_need = hit / n
            net = save - cfg.twm_lambda_s_per_gb * nbytes / 1e9 * (1.0 - p_need)
            if save > 0 and net >= 0:
                scored.append((net, tgt, p_need, method))
        scored.sort(key=lambda z: -z[0])             # rank by net benefit (Proposition 1)
        budget = cfg.twm_k - len([mm for mm in a.copies if mm != s])  # includes in-flight replicas
        for net, tgt, p_need, method in scored:
            if budget <= 0:
                break
            if not self.has_state_at(a, tgt):
                sim.start_replica(a, tgt, method, "twm", p_hint=p_need)
                budget -= 1
        nxt()

    def on_handover(self, a, old, new):
        # reactive fallback: start immediately (during decoding: snapshot of the stable prefix;
        # the step's new tokens are completed in the following tool window, or at resume)
        tgt = self.resume_node_if_attached(a, new)
        if tgt != a.primary and not self.has_state_at(a, tgt):
            self.sim.start_replica(a, tgt, "hybrid", "reactive")

    def evict_score(self, c):
        """Learning-augmented eviction: evict the copy whose predicted next use is
        furthest (Belady with predictions); replicas weighted by 1-p."""
        a = c.agent
        now = self.sim.eng.now
        if a.phase == "tool" and a.sess is not None:
            lo, hi = self._tool_interval(a)
            nxt = a.tool_start + hi
            if nxt < now:                      # prediction violated -> doubling
                nxt = now + (now - a.tool_start)
        else:
            nxt = now
        if c.node != a.primary:
            nxt += 1000.0 * (1.0 - c.p_hint)
        return nxt


class TWMPoint(TWM):
    name = "TWM-Point"
    use_conformal = False


# ---- component ablations (each removes one mechanism of TWM) ----
class TWMNoTool(TWM):
    """No predictive tool-window decisions: decode-phase prefetch + the deterministic tool-window
    sync of ctHO+Sync + reactive fallback."""
    name = "TWM-noTool"
    use_tool_window = False


class TWMNoDecode(TWM):
    """No decode-phase prefetch: only tool-window decisions + reactive fallback."""
    name = "TWM-noDecode"

    def __init__(self, sim):
        super().__init__(sim)
        self.cfg = dataclasses.replace(sim.cfg, twm_decode_prefetch=False)


class TWMNoCompute(TWM):
    """Without compute awareness: proactive copies always use the hybrid split."""
    name = "TWM-noC"
    compute_aware = False


class TWMNoHedge(TWM):
    """No hedging: at most one destination (K=1)."""
    name = "TWM-K1"

    def __init__(self, sim):
        super().__init__(sim)
        self.cfg = dataclasses.replace(sim.cfg, twm_k=1)


class Clairvoyant(BasePolicy):
    """Reference with perfect knowledge of tool durations and future handovers."""
    name = "Clairvoyant"
    recovery = "hybrid"

    def on_tool_start(self, a):
        tr = a.tool_end_time
        tgt = self.resume_node_if_attached(a, a.traj.node_at(tr))
        if tgt != a.primary and not self.has_state_at(a, tgt):
            self.sim.start_replica(a, tgt, "hybrid", "oracle")

    def on_step_start(self, a, n):
        """Knows this step's true token counts and the next tool's true duration, hence
        (up to GPU contention) when the next resume happens and where the user will be:
        prepares the stable prefix there at the earliest possible moment."""
        cfg, sim = self.cfg, self.sim
        st = a.sess.steps[a.step_i]
        if st.tool is None or a.ctx == 0:
            return
        t_step = sim.prefill_work(st.in_tokens, a.ctx) + st.out_tokens / cfg.decode_req_tps
        t_res = sim.eng.now + t_step + st.tool_dur
        tgt = self.resume_node_if_attached(a, a.traj.node_at(t_res))
        if tgt != n and not self.has_state_at(a, tgt):
            sim.start_replica(a, tgt, "hybrid", "oracle")

    def on_handover(self, a, old, new):
        if a.phase == "llm":
            tgt = self.resume_node_if_attached(a, new)
            if tgt != a.primary and not self.has_state_at(a, tgt):
                self.sim.start_replica(a, tgt, "hybrid", "reactive")
        elif a.phase in ("tool", "resume"):
            tgt = self.resume_node_if_attached(a, new)
            if tgt != a.primary and not self.has_state_at(a, tgt):
                self.sim.start_replica(a, tgt, "hybrid", "reactive")

    def evict_score(self, c):
        a = c.agent
        if a.phase == "tool" and a.sess is not None:
            return a.tool_end_time
        return self.sim.eng.now


POLICIES = {p.name: p for p in (Recompute, ReactiveKV, CtHO, CtHOSync, Pallas, PallasStream, Continuum, MORI,
                                TWM, TWMPoint, TWMNoTool, TWMNoDecode, TWMNoHedge, TWMNoCompute, Clairvoyant)}
POLICIES["TWM-SyncOnly"] = CtHOSync      # old name used in earlier result files
