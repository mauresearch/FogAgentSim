"""Parameter sweeps with CSV tables, figures and a Markdown report (lighter than run_r2.py).

Usage
-----
  python run_experiments.py --quick              # ~30-60 min on 2 cores (3 seeds, 900 s)
  python run_experiments.py                      # full: 5 seeds, 1800 s
  python run_experiments.py --only main bandwidth --seeds 10
  python run_experiments.py --jobs 8             # parallel worker processes

Outputs in results/<experiment>/ : raw.csv (one row per run), summary.csv
(mean and 95% CI over seeds) and figures (PNG + PDF).
"""
import argparse
import csv
import math
import os
import statistics as S
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fogsim import Config  # noqa: E402
from fogsim.parallel import job as _job  # noqa: E402
from fogsim.runner import get_calibration  # noqa: E402

# Real-map traces (see sumo_traces/): path from the environment variable FOGSIM_TRACE or the default file
TRACE_FILE = os.environ.get("FOGSIM_TRACE", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "sumo_traces", "city_traces.csv"))

ALL = ["Recompute", "ReactiveKV", "ctHO", "Pallas", "Continuum", "MORI", "TWM", "TWM-Point", "Clairvoyant"]
CORE = ["Recompute", "ReactiveKV", "ctHO", "Pallas", "TWM", "Clairvoyant"]

# name -> (x-axis label, [(x value, config overrides)], policies)
EXPERIMENTS = {
    "main": ("setting", [("default", {})], ALL),
    "bandwidth": ("Backhaul bandwidth per link (Gbps)",
                  [(b, {"backhaul_gbps": b}) for b in (0.3, 1.0, 2.0, 4.5, 10.0)], ALL),
    "speed": ("Mean vehicle speed (m/s)",
              [(v, {"speed_mean": v}) for v in (8.0, 13.9, 20.0, 28.0)], CORE + ["TWM-Point"]),
    "load": ("Number of mobile agents (users)",
             [(n, {"n_users": n}) for n in (72, 144, 216)], ALL),
    "memory": ("GPU memory for KV cache per node (GB)",
               [(g, {"gpu_kv_gb": g}) for g in (5.0, 8.0, 18.0)], ALL),
    "toolpred": ("Tool-duration predictor log-error std (sigma)",
                 [(s, {"tool_pred_sigma": s}) for s in (0.1, 0.35, 0.7, 1.0, 1.5)],
                 ["ctHO", "Pallas", "TWM", "TWM-Point", "Clairvoyant"]),
    "lambda": ("Bandwidth price lambda (s per GB)",
               [(l, {"twm_lambda_s_per_gb": l}) for l in (0.0, 0.1, 0.3, 1.0, 3.0)],
               ["TWM", "TWM-Point"]),
    "detour": ("Max detour hops allowed after HO",
               [(h, {"max_detour_hops": h}) for h in (0, 1)], ALL),
    "localtool": ("Share of tool calls hosted on the local fog node",
                  [(q, {"p_local_tool": q}) for q in (0.0, 0.5, 1.0)], ["ctHO", "Pallas", "TWM", "TWM-Point"]),
    # real road network + SUMO vehicles instead of the Manhattan model (needs TRACE_FILE)
    "trace": ("setting", [("city", {"mobility": "trace", "trace_file": TRACE_FILE})],
              ALL + ["TWM-SyncOnly"]),
    # component ablation: each variant removes one mechanism of TWM
    "ablation": ("variant", [("default", {})],
                 ["TWM", "TWM-noTool", "TWM-noDecode", "TWM-K1", "TWM-Point", "TWM-SyncOnly", "Pallas", "ctHO", "Clairvoyant"]),
}

METRICS = ["sit_mean", "sit_p50", "sit_p95", "sit_p99", "sit_zero_frac", "sit_state_mean", "sit_mem_mean",
           "sit_state_p95", "interrupt_per_task_s", "tasks_moved_frac", "moved_tasks_uninterrupted_frac",
           "stall_mean", "stall_p99",
           "jct_mean", "jct_p95", "net_GB", "wasted_GB", "byte_hops_GB", "replica_prefill_Mtok",
           "recovery_prefill_Mtok", "pcie_GB", "mem_wait_s", "drops", "overcommit", "moved_resumes",
           "sessions", "ho", "ho_in_tool_frac", "unfinished_agents", "wall_s",
           "sit_gt100_frac", "sit_gt500_frac", "gpu_util", "ep_cov_dest", "ep_cov_time", "ep_pruned_miss_frac",
           "recoveries", "path_delay_ms_per_step", "gpu_util_max"]


def t95(n):
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    return table.get(n - 1, 1.96)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["x"], r["policy"]), []).append(r)
    out = []
    for (x, pol), rs in groups.items():
        row = {"x": x, "policy": pol, "n_seeds": len(rs),
               # runs whose queues never drained (offered load > capacity): metrics are biased
               "unstable_runs": sum(1 for r in rs if float(r.get("unfinished_agents", 0) or 0) > 0)}
        for m in METRICS:
            v = [float(r[m]) for r in rs if r.get(m) is not None and not math.isnan(float(r[m]))]
            if not v:
                row[m], row[m + "_ci"] = math.nan, math.nan
                continue
            mu = S.fmean(v)
            ci = t95(len(v)) * S.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0
            row[m], row[m + "_ci"] = mu, ci
        out.append(row)
    return out


def resummarize(out="results", names=None):
    """Rebuild summary.csv files from raw.csv (e.g. after changing the summary code)."""
    import plot
    names = names or [n for n in sorted(os.listdir(out)) if os.path.exists(os.path.join(out, n, "raw.csv"))]
    for exp in names:
        rows = plot.read(os.path.join(out, exp, "raw.csv"))
        write_csv(os.path.join(out, exp, "summary.csv"), summarize(rows))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# experiments that carry the ablation claim (TWM vs TWM-Point) get more seeds in full mode
FULL_SEEDS_OVERRIDE = {"main": 10, "toolpred": 10, "lambda": 10, "bandwidth": 10, "ablation": 10, "trace": 10}


def trace_coverage(ov, base):
    """Empirical coverage of the trace predictor on held-out test vehicles (target 1 - alpha)."""
    import random
    from fogsim.tracemob import TracePredictor, get_world
    cfg = Config(**{**base, **ov, "seed": 1})
    w = get_world(cfg)
    p = TracePredictor(w, w.cfg, random.Random(5))
    p.cal = get_calibration(cfg)
    (cd, ct, sz), _ = p.coverage(2026, 5000)
    return [{"target": 1 - cfg.conformal_alpha, "dest_set_coverage": cd, "time_interval_coverage": ct,
             "mean_set_size": sz, "grid": f"{w.cfg.grid_nx}x{w.cfg.grid_ny}", "train_veh": len(w.ids_train),
             "calib_veh": len(w.ids_calib), "test_veh": len(w.ids_test)}]


def run(names=None, seeds=5, sim_time=1800.0, jobs=None, out="results", seeds_override=None):
    """Run the selected experiments. jobs=1 runs everything in this process (no multiprocessing).
    seeds_override: {experiment: n_seeds} for experiments that need more statistical power."""
    seeds_override = seeds_override or {}
    base = {"sim_time": sim_time}
    names = names or list(EXPERIMENTS)
    if "trace" in names and not os.path.exists(TRACE_FILE):
        print(f"NOTE: skipping experiment 'trace' (no trace file at {TRACE_FILE}; see sumo_traces/)")
        names = [n for n in names if n != "trace"]
    jobs = jobs or os.cpu_count() or 1
    for exp in names:
        if exp not in EXPERIMENTS:
            raise ValueError(f"unknown experiment '{exp}'. Choose from: {list(EXPERIMENTS)}")
    print("Calibrating mobility predictor (cached after the first time) ...", flush=True)
    for exp in names:
        for _, ov in EXPERIMENTS[exp][1]:
            for s in range(1, seeds_override.get(exp, seeds) + 1):
                get_calibration(Config(**{**base, **ov, "seed": s}))
    for exp in names:
        xlabel, points, pols = EXPERIMENTS[exp]
        ns = seeds_override.get(exp, seeds)
        tasks = [(exp, x, ov, p, s, base) for x, ov in points for p in pols for s in range(1, ns + 1)]
        t0 = time.time()
        print(f"[{exp}] {len(tasks)} runs on {jobs} process(es) ...", flush=True)
        rows = []

        def progress(k):
            if k % 10 == 0 or k == len(tasks):
                print(f"   {k}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
        if jobs == 1:
            for k, t in enumerate(tasks, 1):
                rows.append(_job(t))
                progress(k)
        else:
            with Pool(jobs) as pool:
                for k, r in enumerate(pool.imap_unordered(_job, tasks), 1):
                    rows.append(r)
                    progress(k)
        d = os.path.join(out, exp)
        os.makedirs(d, exist_ok=True)
        write_csv(os.path.join(d, "raw.csv"), rows)
        if exp == "trace":
            write_csv(os.path.join(d, "predictor_coverage.csv"), trace_coverage(points[0][1], base))
        write_csv(os.path.join(d, "summary.csv"), summarize(rows))
        bad = [r for r in rows if r["unfinished_agents"]]
        if bad:
            print(f"   WARNING: {len(bad)} runs ended with unfinished agents")
    from plot import plot_all
    plot_all(out, names)
    try:
        import analyze
        analyze.main_with(out)
    except Exception as e:  # report generation is optional
        print("report skipped:", e)
    print("done ->", os.path.abspath(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds, 900 s simulated time")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--sim-time", type=float, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of: " + " ".join(EXPERIMENTS))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    seeds = a.seeds or (3 if a.quick else 5)
    sim_time = a.sim_time or (900.0 if a.quick else 1800.0)
    run(a.only, seeds, sim_time, a.jobs, a.out,
        seeds_override=None if (a.quick or a.seeds) else FULL_SEEDS_OVERRIDE)


if __name__ == "__main__":
    main()
