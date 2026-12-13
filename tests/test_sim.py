"""Correctness tests. Run:  python -m pytest -q tests   (or: python tests/test_sim.py)"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fogsim import Config, POLICIES
from fogsim.engine import Engine, FluidSystem
from fogsim.mobility import Geometry, make_trajectories
from fogsim.predictors import MobilityPredictor, ToolPredictor
from fogsim.runner import get_calibration
from fogsim.sim import Simulator
from fogsim.workload import Workload


def test_fluid_fair_share_and_caps():
    eng = Engine()
    fs = FluidSystem(eng, {"L": 10.0})
    done = {}
    fs.add(10.0, ["L"], on_done=lambda: done.setdefault("a", eng.now))
    fs.add(10.0, ["L"], on_done=lambda: done.setdefault("b", eng.now))
    eng.run()
    # two equal flows share 10 units/s -> both finish at t=2
    assert abs(done["a"] - 2.0) < 1e-9 and abs(done["b"] - 2.0) < 1e-9
    eng = Engine()
    fs = FluidSystem(eng, {"L": 10.0})
    fs.add(1.0, ["L"], cap=1.0, on_done=lambda: done.__setitem__("c", eng.now))
    fs.add(9.0, ["L"], on_done=lambda: done.__setitem__("d", eng.now))
    eng.run()
    # capped flow gets 1, the other gets 9 -> both finish at t=1
    assert abs(done["c"] - 1.0) < 1e-9 and abs(done["d"] - 1.0) < 1e-9


def test_fluid_multihop_maxmin():
    eng = Engine()
    fs = FluidSystem(eng, {"A": 10.0, "B": 4.0})
    t = {}
    fs.add(4.0, ["A", "B"], on_done=lambda: t.__setitem__("x", eng.now))   # bottleneck B
    fs.add(12.0, ["A"], on_done=lambda: t.__setitem__("y", eng.now))
    eng.run()
    # max-min: x=4 on B... x limited by B (4 shared only by x) and A (10/2=5) -> x=4, y=6
    assert abs(t["x"] - 1.0) < 1e-9
    # after x finishes at t=1, y has 12-6=6 left at rate 10 -> 1.6
    assert abs(t["y"] - 1.6) < 1e-9


def test_conformal_coverage():
    cfg = Config()
    geo = Geometry(cfg)
    mp = MobilityPredictor(geo, cfg, random.Random(3))
    mp.cal = get_calibration(cfg)
    (cd, ct, _), per = mp.coverage(4242, 1500)
    a = cfg.conformal_alpha
    assert cd >= 1 - a - 0.03, cd
    assert ct >= 1 - a - 0.03, ct
    tp = ToolPredictor(cfg, 9)
    rng = random.Random(1)
    hit = 0
    for _ in range(4000):
        tool = rng.choice(cfg.tools)
        T = rng.lognormvariate(math.log(tool.median_s), tool.sigma)
        _, lo, hi = tp.predict(tool, T, rng.gauss(0, 1))
        hit += lo <= T <= hi
    assert hit / 4000 >= 1 - a - 0.02


def test_common_random_numbers():
    cfg = Config(n_users=8)
    geo = Geometry(cfg)
    t1 = make_trajectories(cfg, geo, 8, cfg.seed, 1000)
    t2 = make_trajectories(cfg, geo, 8, cfg.seed, 1000)
    assert all(a.ho_t == b.ho_t for a, b in zip(t1, t2))
    w1, w2 = Workload(cfg, 3), Workload(cfg, 3)
    for _ in range(5):
        s1, s2 = w1.next_session(), w2.next_session()
        assert [(s.in_tokens, s.out_tokens, s.tool_dur) for s in s1.steps] == \
               [(s.in_tokens, s.out_tokens, s.tool_dur) for s in s2.steps]


def test_recompute_matches_analytic():
    """Single user, no contention: Recompute stall after HO must equal a*ctx + b (ctHO prefill model)."""
    cfg = Config(n_users=1, sim_time=3000, warmup=0, seed=5)
    sim = Simulator(cfg, POLICIES["Recompute"], calib=get_calibration(cfg))
    rec = []
    orig = sim._begin

    def spy(a, n):
        if a.step_i > 0 and n != a.primary:
            rec.append((sim.eng.now - a.t_req, a.ctx))
        orig(a, n)
    sim._begin = spy
    sim.run()
    assert rec, "no handover-affected resumes"
    for stall, ctx in rec:
        assert abs(stall - (ctx / cfg.prefill_tps + cfg.prefill_overhead_s)) < 1e-6, (stall, ctx)


def test_reactive_transfer_time_single_user():
    """Single user: if HO happens in a tool window, ReactiveKV stall = max(0, S/B + lat - remaining)."""
    cfg = Config(n_users=1, sim_time=3000, warmup=0, seed=7, backhaul_gbps=1.0)
    sim = Simulator(cfg, POLICIES["ReactiveKV"], calib=get_calibration(cfg))
    events = {}
    orig_ho, orig_begin = sim._ho, sim._begin

    def ho(a, f, t):
        if a.phase == "tool" and a.ctx > 0:
            events[a.tool_seq] = (sim.eng.now, a.ctx, a.tool_end_time, f, t)
        orig_ho(a, f, t)

    checked = []

    def begin(a, n):
        ev = events.get(a.tool_seq)
        if ev and n != a.primary and a.step_i > 0:
            t_ho, ctx, t_end, f, t = ev
            if ctx == a.ctx and sim.geo.hops(f, t) == 1:
                xfer = ctx * cfg.kv_bytes_per_token / (cfg.backhaul_gbps * 1e9 / 8) + cfg.hop_latency_s
                expect = max(0.0, t_ho + xfer - t_end)
                checked.append((sim.eng.now - a.t_req, expect))
        orig_begin(a, n)
    sim._ho, sim._begin = ho, begin
    # re-register HO events with the spy
    sim.run()
    assert checked, "no HO inside a tool window"
    for got, exp in checked:
        assert abs(got - exp) < 1e-6, (got, exp)


def test_invariants_and_no_deadlock():
    for kw in ({}, {"gpu_kv_gb": 3.0}, {"max_detour_hops": 1}):
        cfg = Config(sim_time=400, warmup=0, n_users=72, **kw)
        for name in ("ctHO", "Pallas", "Continuum", "MORI", "TWM", "Clairvoyant"):
            sim = Simulator(cfg, POLICIES[name], calib=get_calibration(cfg))
            r = sim.run()
            assert r["unfinished_agents"] == 0, (name, kw)
            for n in sim.nodes:
                assert abs(n.mem.gused) < 1e-3 and abs(n.mem.cused) < 1e-3, (name, kw, n.mem.gused)
                assert n.mem.peak_g <= n.mem.gcap + 1e-6 or r["overcommit"] > 0


def test_workload_matches_published_traces():
    """Generated tasks must reproduce Continuum Table 2 (turns, tokens/program, tool time)."""
    import statistics as S
    cfg = Config()
    st = {}
    for u in range(200):
        w = Workload(cfg, u)
        for _ in range(15):
            s = w.next_session()
            d = st.setdefault(s.profile, {"n": [], "tpp": [], "tool": []})
            ctx = tpp = 0
            for x in s.steps:
                ctx += x.in_tokens
                tpp += ctx
                ctx += x.out_tokens
                if x.tool:
                    d["tool"].append(x.tool_dur)
            d["n"].append(len(s.steps))
            d["tpp"].append(tpp)
    ref = {p.name: p for p in cfg.profiles}
    for name, d in st.items():
        p = ref[name]
        assert abs(S.fmean(d["n"]) - p.turns_mean) < 0.25, name
        assert abs(S.fmean(d["tpp"]) / p.tokens_per_program - 1) < 0.05, name
        assert abs(S.fmean(d["tool"]) / p.tool_mean_s - 1) < 0.10, name


def test_no_lost_agents_regression():
    """Regression: a cancelled replication must not strand a waiting resume (found at 28 m/s)."""
    cfg = Config(sim_time=900, speed_mean=28.0, seed=2)
    sim = Simulator(cfg, POLICIES["Pallas"], calib=get_calibration(cfg))
    assert sim.run()["unfinished_agents"] == 0


def test_sit_decomposition_adds_up():
    """Every migrated resume: SIT = wait for KV state + wait for GPU memory (exactly)."""
    cfg = Config(sim_time=600, seed=4, gpu_kv_gb=5.0)
    sim = Simulator(cfg, POLICIES["TWM"], calib=get_calibration(cfg))
    sim.run()
    assert sim.moved_stalls
    for t, a, b in zip(sim.moved_stalls, sim.moved_state_wait, sim.moved_mem_wait):
        assert a >= -1e-12 and b >= -1e-12 and abs(t - (a + b)) < 1e-9


def test_effective_bandwidth_is_fair_share():
    cfg = Config(n_users=1, sim_time=10)
    sim = Simulator(cfg, POLICIES["ctHO"], calib=get_calibration(cfg))
    assert abs(sim.effective_bw(0, 1) - sim.link_bw) < 1e-6
    sim.net.add(1e12, [(0, 1)])
    sim.net.add(1e12, [(0, 1)])
    assert abs(sim.effective_bw(0, 1) - sim.link_bw / 3) < 1e-6   # two flows + the new one
    assert abs(sim.effective_bw(1, 2) - sim.link_bw) < 1e-6       # other link unaffected


def test_clairvoyant_is_a_credible_reference():
    """The oracle reference must not be beaten by the proposed method (paired, same seed)."""
    worse = 0
    for seed in (1, 2):
        cfg = Config(sim_time=900, seed=seed, backhaul_gbps=1.0)
        c = Simulator(cfg, POLICIES["Clairvoyant"], calib=get_calibration(cfg)).run()["sit_mean"]
        t = Simulator(cfg, POLICIES["TWM"], calib=get_calibration(cfg)).run()["sit_mean"]
        worse += t < 0.9 * c
    assert worse == 0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("PASS", k)


def test_deterministic_under_memory_pressure():
    """Regression: eviction ties must not depend on object addresses (set iteration order)."""
    import subprocess
    code = ("import sys; sys.path.insert(0, %r)\n"
            "from fogsim import Config, POLICIES\n"
            "from fogsim.runner import get_calibration\n"
            "from fogsim.sim import Simulator\n"
            "cfg = Config(sim_time=400, warmup=0, n_users=72, gpu_kv_gb=3.0)\n"
            "print(repr(Simulator(cfg, POLICIES['TWM-Point'], calib=get_calibration(cfg)).run()['sit_mean']))\n"
            % os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
            for _ in range(2)}
    assert len(outs) == 1, outs


def test_ablation_variants_run():
    cfg = Config(sim_time=300, warmup=0, n_users=72)
    for name in ("TWM-noTool", "TWM-noDecode", "TWM-K1", "TWM-SyncOnly"):
        r = Simulator(cfg, POLICIES[name], calib=get_calibration(cfg)).run()
        assert r["unfinished_agents"] == 0, name


def test_trace_mobility_mode(tmp_path):
    """Trace-driven mobility: synthetic vehicles bouncing on straight roads across 300 m cells."""
    import csv as _csv
    p = tmp_path / "tr.csv"
    rng = random.Random(3)
    with open(p, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["t", "veh", "x", "y", "speed"])
        for v in range(60):
            horiz = v % 2 == 0
            lane = 50 + 100 * rng.randrange(17)
            pos, d, sp = rng.uniform(0, 1800), rng.choice((-1, 1)), rng.uniform(8, 15)
            for t in range(0, 4600):
                pos += d * sp
                if pos < 0 or pos > 1800:
                    d, pos = -d, min(max(pos, 0), 1800)
                x, y = (pos, lane) if horiz else (lane, pos)
                w.writerow([t, f"v{v}", round(x, 2), round(y, 2), sp])
    cfg = Config(mobility="trace", trace_file=str(p), sim_time=300, warmup=0, n_users=24)
    for name in ("ctHO", "TWM", "Clairvoyant"):
        sim = Simulator(cfg, POLICIES[name], calib=get_calibration(cfg))
        r = sim.run()
        assert r["unfinished_agents"] == 0 and r["ho"] > 0, name
    assert sim.geo.nx == 6 and sim.geo.ny == 6
    # the cached map must not freeze the seed (or any other setting) of the first run
    r1 = Simulator(cfg, POLICIES["ctHO"], calib=get_calibration(cfg)).run()
    cfg2 = cfg.with_(seed=2)
    r2 = Simulator(cfg2, POLICIES["ctHO"], calib=get_calibration(cfg2)).run()
    assert r1["sit_mean"] != r2["sit_mean"] or r1["sessions"] != r2["sessions"]
