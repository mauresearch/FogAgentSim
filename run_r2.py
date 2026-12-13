"""Run the experiments reported in the paper (resumable).

Every finished run is appended to <out>/<exp>/runs.jsonl at once, so an interrupted
invocation can simply be restarted; finished runs are skipped. After each experiment,
raw.csv and summary.csv are (re)written from runs.jsonl. Output folder: results_r2/
(override with the FOGSIM_OUT environment variable).

    python run_r2.py                      # all experiments, in the order of PLAN
    python run_r2.py main ablation        # selected experiments only
    python make_paper_tables.py           # LaTeX tables and figures from results_r2/

The "trace" experiment needs the three SUMO traces described in README.md; it is
skipped with a message if they are missing.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_experiments as R  # noqa: E402
from fogsim import Config  # noqa: E402
from fogsim.parallel import job  # noqa: E402
from fogsim.runner import get_calibration  # noqa: E402

OUT = os.environ.get("FOGSIM_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_r2"))
HERE = os.path.dirname(os.path.abspath(__file__))
TRACES = [os.path.join(HERE, "sumo_traces", f"monaco_s{s}.csv") for s in (42, 43, 44)]

BASE6 = ["ctHO", "ctHO+Sync", "Pallas+Stream", "TWM", "TWM-Point", "Clairvoyant"]
MAIN = ["Recompute", "ReactiveKV", "ctHO", "ctHO+Sync", "Pallas", "Pallas+Stream", "Continuum", "MORI",
        "TWM", "TWM-Point", "Clairvoyant"]
LAMBDAS = (0.0, 0.1, 0.3, 1.0, 3.0)
T10 = list(range(1, 11))
T5 = list(range(1, 6))
TUNE = list(range(101, 106))     # held-out seeds, used only to choose lambda

PLAN = {
    "tune_lambda": ([(l, {"twm_lambda_s_per_gb": l}) for l in LAMBDAS], ["TWM"], TUNE),
    "main": ([("default", {})], MAIN, T10),
    "ablation": ([("default", {})], ["TWM", "TWM-noTool", "TWM-noDecode", "TWM-K1", "TWM-noC", "TWM-Point",
                                     "ctHO+Sync"], T10),
    "bandwidth": ([(b, {"backhaul_gbps": b}) for b in (0.3, 1.0, 2.0, 4.5, 10.0)],
                  ["Recompute", "ReactiveKV", "ctHO", "ctHO+Sync", "Pallas+Stream", "TWM", "TWM-Point",
                   "Clairvoyant"], T10),
    "toolpred": ([(s, {"tool_pred_sigma": s}) for s in (0.1, 0.35, 0.7, 1.0, 1.5)]
                 + [("type", {"tool_pred_mode": "type"})], ["ctHO+Sync", "TWM", "TWM-Point", "Clairvoyant"], T10),
    "lambda": ([(l, {"twm_lambda_s_per_gb": l}) for l in LAMBDAS], ["TWM", "TWM-Point"], T10),
    "speed": ([(v, {"speed_mean": v}) for v in (8.0, 13.9, 20.0, 28.0)], BASE6, T5),
    "memory": ([(g, {"gpu_kv_gb": g}) for g in (5.0, 8.0, 18.0)], BASE6 + ["TWM-K1", "TWM-noC"], T5),
    "detour": ([(h, {"max_detour_hops": h}) for h in (0, 1, 2, 99)], ["ctHO", "ctHO+Sync", "TWM", "Clairvoyant"], T5),
    "localtool": ([(q, {"p_local_tool": q}) for q in (0.0, 0.5, 1.0)], ["ctHO+Sync", "TWM", "TWM-Point"], T5),
    "serialize": ([(g, {"kv_serialize_GBps": g}) for g in (0.5, 1.6)], BASE6, T5),
    "loadsat_noc": ([(k, {"n_users": 36 * k}) for k in (12, 24)], ["TWM-noC"], T5),
    "loadsat": ([(k, {"n_users": 36 * k}) for k in (4, 12, 18, 24)], BASE6, T5),
    "quad": ([("A100+attention", {"prefill_quad_s": 2.5925e-9})], BASE6 + ["Pallas"], T10),
    "gpubound": ([("laptop", {"kv_bytes_per_token": 57360, "prefill_tps": 1657.85, "prefill_quad_s": 1.6589e-8,
                              "prefill_overhead_s": 0.0})], BASE6 + ["TWM-noC", "Pallas"], T5),
    "trace": ([(f"s{i}", {"mobility": "trace", "trace_file": f}) for i, f in zip((42, 43, 44), TRACES)],
              BASE6 + ["Pallas", "Recompute"], [1, 2, 3, 4]),
}


def key(r):
    return (str(r["x"]), r["policy"], int(r["seed"]))


def run_exp(exp, extra_points=None):
    if exp == "trace" and not all(os.path.exists(f) for f in TRACES):
        print("[trace] skipped: missing trace files (see README.md, section 'Real road network')", flush=True)
        return
    points, pols, seeds = PLAN[exp]
    if extra_points:
        points = extra_points
    d = os.path.join(OUT, exp)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "runs.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    done.add(key(json.loads(line)))
    base = {"sim_time": 1800.0}
    tasks = [(exp, x, ov, p, s, base) for x, ov in points for p in pols for s in seeds
             if (str(x), p, s) not in done]
    print(f"[{exp}] {len(tasks)} runs to do ({len(done)} done)", flush=True)
    for _, ov in points:
        for s in seeds:
            get_calibration(Config(**{**base, **ov, "seed": s}))
    t0 = time.time()
    if tasks:
        with Pool(2) as pool, open(path, "a") as f:
            for k, r in enumerate(pool.imap_unordered(job, tasks), 1):
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                if k % 10 == 0 or k == len(tasks):
                    print(f"   {exp} {k}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    rows = [json.loads(line) for line in open(path) if line.strip()]
    R.write_csv(os.path.join(d, "raw.csv"), rows)
    R.write_csv(os.path.join(d, "summary.csv"), R.summarize(rows))
    print(f"DONE {exp}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(PLAN)
    for n in names:
        run_exp(n)
