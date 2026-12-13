"""Worker function for parallel runs. Lives inside the package (not in a script)
so it can be pickled on Windows / Spyder, where processes are *spawned*."""
from .config import Config
from .runner import run_one


def job(args):
    exp, x, overrides, policy, seed, base = args
    cfg = Config(**{**base, **overrides, "seed": seed})
    r = run_one(cfg, policy)
    r.update({"experiment": exp, "x": x})
    return r
