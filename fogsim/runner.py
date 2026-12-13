"""Run one (config, policy) pair; mobility calibration is cached on disk."""
import os
import pickle
import random
import time

from .config import MOBILITY_FIELDS
from .mobility import Geometry
from .policies import POLICIES
from .predictors import MobilityPredictor
from .sim import Simulator

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")


def get_calibration(cfg):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"mobcal_{cfg.key(MOBILITY_FIELDS)}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    if cfg.mobility == "trace":
        from .tracemob import TracePredictor, get_world
        w = get_world(cfg)
        mp = TracePredictor(w, cfg.with_(grid_nx=w.cfg.grid_nx, grid_ny=w.cfg.grid_ny), random.Random(cfg.seed + 777))
    else:
        geo = Geometry(cfg)
        mp = MobilityPredictor(geo, cfg, random.Random(cfg.seed + 777))
    cal = mp.calibrate(cfg.seed + 100_000, cfg.calib_samples)
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(cal, f)
    os.replace(tmp, path)
    return cal


def run_one(cfg, policy_name, extra=None):
    t0 = time.time()
    cal = get_calibration(cfg)
    sim = Simulator(cfg, POLICIES[policy_name], calib=cal)
    out = sim.run()
    out["seed"] = cfg.seed
    out["wall_s"] = round(time.time() - t0, 2)
    if extra:
        out.update(extra)
    return out
