"""Agentic workload calibrated to published traces (see config.py, [S5] [S7]).

Each task belongs to a profile (SWE-Bench-like or BFCL-web-like). For a profile
with mean turns n, accumulated prompt tokens per task TPP, initial prompt S0
and append-to-output ratio r, the mean tokens added per turn g solves
    TPP = E[n] * S0 + g * E[n(n-1)/2]
and is split into generated tokens o = g/(1+r) and appended tool-result
tokens a = g*r/(1+r). Tool durations are log-normal with the measured mean
and standard deviation. All draws come from a per-user RNG in a fixed order,
so every policy sees identical tasks (common random numbers).
"""
import math
import random

from .config import lognormal_from_mean_sd


class Step:
    __slots__ = ("in_tokens", "out_tokens", "tool", "tool_dur", "z")

    def __init__(self, in_tokens, out_tokens, tool, tool_dur, z):
        self.in_tokens = in_tokens
        self.out_tokens = out_tokens
        self.tool = tool          # ToolType or None (final step)
        self.tool_dur = tool_dur  # true tool execution time (s)
        self.z = z                # standard-normal draw for the duration predictor


class Session:
    __slots__ = ("steps", "profile")

    def __init__(self, steps, profile):
        self.steps = steps
        self.profile = profile


def profile_token_means(cfg, p):
    s0 = (cfg.sys_tokens_min + cfg.sys_tokens_max) / 2 + (cfg.query_tokens_min + cfg.query_tokens_max) / 2
    e_pairs = (p.turns_sd ** 2 + p.turns_mean ** 2 - p.turns_mean) / 2.0
    g = max(50.0, (p.tokens_per_program - p.turns_mean * s0) / e_pairs)
    o = g / (1.0 + p.append_to_output)
    return o, g - o


class Workload:
    def __init__(self, cfg, uid):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed * 2_000_003 + uid * 104729 + 7)
        self.profiles = list(cfg.profiles)
        self.pw = [p.weight for p in self.profiles]
        tools = {t.name: t for t in cfg.tools}
        self.prof = {}
        for p in self.profiles:
            o, a = profile_token_means(cfg, p)
            med, sig = lognormal_from_mean_sd(p.tool_mean_s, p.tool_sd_s)
            self.prof[p.name] = (o, a, med, sig, tools[p.name + "_local"], tools[p.name + "_remote"])

    def think_time(self):
        return self.rng.expovariate(1.0 / self.cfg.think_mean_s)

    def _lognorm_mean(self, mean, sigma):
        return self.rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)

    def next_session(self):
        c, rng = self.cfg, self.rng
        p = rng.choices(self.profiles, weights=self.pw)[0]
        o, a, med, sig, t_loc, t_rem = self.prof[p.name]
        n = max(2, int(round(rng.gauss(p.turns_mean, p.turns_sd))))
        steps, ctx = [], 0
        for k in range(n):
            if k == 0:
                tin = rng.randint(c.sys_tokens_min, c.sys_tokens_max) + \
                      rng.randint(c.query_tokens_min, c.query_tokens_max)
            else:
                tin = max(1, int(self._lognorm_mean(a, c.append_tokens_sigma)))
            tout = max(1, int(self._lognorm_mean(o, c.out_tokens_sigma)))
            tool = t_loc if rng.random() < c.p_local_tool else t_rem
            dur = rng.lognormvariate(math.log(med), sig)
            z = rng.gauss(0.0, 1.0)
            if ctx + tin + tout > c.max_ctx:
                break
            last = k == n - 1
            steps.append(Step(tin, tout, None if last else tool, dur, z))
            ctx += tin + tout
        if steps and steps[-1].tool is not None:
            steps[-1].tool = None
        return Session(steps, p.name)
