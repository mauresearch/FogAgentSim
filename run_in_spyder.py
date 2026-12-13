# -*- coding: utf-8 -*-
"""
=====================================================================
  اجرای همه آزمایش‌ها از داخل Spyder
  Run ALL experiments from Spyder: open this file and press F5.
=====================================================================
Only change the settings in the box below.
Results (CSV tables, figures, REPORT.md) are written to the folder `results`
next to this file.
"""
import os
import sys

# ------------------------- SETTINGS / تنظیمات --------------------------
MODE = "quick"        # "test"  : ~2 min sanity check (1 experiment, 1 seed, short)
                      # "quick" : 3 seeds, 900 s simulated  (draft figures)
                      # "full"  : 5 seeds (10 for main/toolpred/lambda), 1800 s simulated
EXPERIMENTS = None    # None = all. Or a subset, e.g. ["main", "bandwidth"]
                      # names: main, bandwidth, speed, load, memory, toolpred, lambda, detour
JOBS = None           # None = use all CPU cores.  Set 1 if you get a multiprocessing error.
OUTPUT_FOLDER = "results"
# -----------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from run_experiments import run, FULL_SEEDS_OVERRIDE  # noqa: E402

if __name__ == "__main__":
    if MODE == "test":
        run(names=["main"], seeds=1, sim_time=300.0, jobs=JOBS, out=OUTPUT_FOLDER + "_test")
    elif MODE == "quick":
        run(names=EXPERIMENTS, seeds=3, sim_time=900.0, jobs=JOBS, out=OUTPUT_FOLDER)
    elif MODE == "full":
        run(names=EXPERIMENTS, seeds=5, sim_time=1800.0, jobs=JOBS, out=OUTPUT_FOLDER,
            seeds_override=FULL_SEEDS_OVERRIDE)   # main, toolpred, lambda: 10 seeds
    else:
        raise ValueError("MODE must be 'test', 'quick' or 'full'")
