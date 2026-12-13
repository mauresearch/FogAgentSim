"""Re-run the main comparison with the state-movement parameters MEASURED on your GPU.

Run after run_testbed.py (it reads testbed_results/summary.json). The measured
KV bytes per token and the measured prefill model p(L) = L/prefill_tps + overhead
replace the published A100 values; everything else is unchanged.
Output: results_testbed/testbed_cal/ (and, if a trace file exists, a second run on the real map).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import run_experiments as R  # noqa: E402

MODEL = "qwen2.5:7b"      # which measured model to use
SEEDS = 5
SUMMARY = os.path.join(HERE, "testbed_results", "summary.json")
OUT = os.path.join(os.path.dirname(HERE), "results_testbed")


def fit_prefill(path):
    """Least-squares fit of the measured prefill times to p(L) = L/tps + c*L^2 + b (b >= 0)."""
    import numpy as np
    with open(path) as f:
        pts = json.load(f)["E1_prefill"]["points"]
    L = np.array([p["L"] for p in pts], float)
    y = np.array([p["prefill_s"] for p in pts], float)
    A = np.vstack([L, L ** 2, np.ones_like(L)]).T
    a, c, b = np.linalg.lstsq(A, y, rcond=None)[0]
    if b < 0:                                   # refit through the origin
        a, c = np.linalg.lstsq(A[:, :2], y, rcond=None)[0]
        b = 0.0
    err = np.max(np.abs((A[:, :2] @ [a, c] + b) - y) / y)
    print(f"prefill fit: {1 / a:.0f} tok/s, c = {c:.3e} s/tok^2, b = {b * 1000:.1f} ms, max rel. error {err:.1%}")
    return float(1 / a), float(max(c, 0.0)), float(b)


def main():
    with open(SUMMARY) as f:
        s = json.load(f)["models"]
    m = s.get(MODEL) or next(v for v in s.values() if "prefill_tps" in v)
    tps, quad, b = fit_prefill(os.path.join(os.path.dirname(SUMMARY), MODEL.replace(":", "_"), "results.json"))
    ov = {"kv_bytes_per_token": int(round(m["kv_bytes_per_token"])), "prefill_tps": tps,
          "prefill_quad_s": quad, "prefill_overhead_s": b}
    print("measured parameters:", ov)
    pols = ["Recompute", "ctHO", "Pallas", "TWM", "TWM-Point", "TWM-SyncOnly", "Clairvoyant"]
    R.EXPERIMENTS["testbed_cal"] = ("setting", [("measured", ov)], pols)
    names = ["testbed_cal"]
    if os.path.exists(R.TRACE_FILE):
        R.EXPERIMENTS["testbed_cal_trace"] = ("setting", [("measured+city", {**ov, "mobility": "trace",
                                                                              "trace_file": R.TRACE_FILE})], pols)
        names.append("testbed_cal_trace")
    R.run(names, seeds=SEEDS, sim_time=1800.0, out=OUT)
    with open(os.path.join(OUT, "measured_parameters.json"), "w") as f:
        json.dump({"model": MODEL, **ov}, f, indent=1)


if __name__ == "__main__":
    main()
