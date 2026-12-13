# -*- coding: utf-8 -*-
"""
Small demo (about 1 minute): runs every method once on a short scenario and
prints a comparison table. Open in Spyder and press F5.
Change any parameter of Config(...) below to explore (see fogsim/config.py).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from fogsim import Config, POLICIES, run_one  # noqa: E402

if __name__ == "__main__":
    cfg = Config(sim_time=600, warmup=60, seed=1)   # e.g. Config(backhaul_gbps=1.0, n_users=216)
    print(f"{'method':12s} {'mean SIT (ms)':>14s} {'P95 SIT (ms)':>13s} {'zero-stall %':>12s} "
          f"{'mean JCT (s)':>12s} {'backhaul GB':>11s}")
    for name in POLICIES:
        r = run_one(cfg, name)
        print(f"{name:12s} {r['sit_mean'] * 1000:14.1f} {r['sit_p95'] * 1000:13.0f} "
              f"{r['sit_zero_frac'] * 100:12.0f} {r['jct_mean']:12.2f} {r['net_GB']:11.1f}")
