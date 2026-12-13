"""Simulation configuration — every default is taken from a published source.

Tags [S#] refer to the SOURCES list at the bottom of this file. The defaults
reproduce the setting of the closest prior work (ctHO [S1]) so that the
comparison is made in *its* operating point; the backhaul sweep spans the
range used by Pallas [S2] (100-500 Mbps) up to ctHO (2-4.5 Gbps).
Parameters marked "assumption" have no direct literature value; they are
either low-impact (verified by sensitivity runs) or swept in an experiment.
"""
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ToolType:
    name: str
    weight: float        # relative frequency among tool calls
    median_s: float      # log-normal median execution time
    sigma: float         # log-normal shape
    local: bool          # True: hosted on the fog node the user is attached to
    round_trips: int = 1 # round trips between agent node and tool host (local tools)


@dataclass(frozen=True)
class WorkloadProfile:
    """One family of agent tasks, parameterised from measured traces."""
    name: str
    weight: float             # share of tasks of this family
    turns_mean: float         # LLM calls per task
    turns_sd: float
    tool_mean_s: float        # mean tool-call duration
    tool_sd_s: float          # std of tool-call duration
    tokens_per_program: float # accumulated prompt tokens over all turns of a task
    append_to_output: float   # tokens appended by the tool result / tokens generated


def lognormal_from_mean_sd(mean, sd):
    s2 = math.log(1.0 + (sd / mean) ** 2)
    return math.exp(math.log(mean) - s2 / 2), math.sqrt(s2)   # (median, sigma)


# Continuum [S5], Table 2 (mean, std): SWE-Bench 10.9 (2.1) turns, tool 925 (3550) ms,
# 70,126 tokens/program; BFCL v4 6.3 (2.3) turns, tool 1,923 (2,133) ms, 93,256 tokens/program.
# Append-to-output ratio: medians ~1.5 for coding agents, up to 7.3 [S7]; web-fetch
# results are long, so BFCL uses the upper value.
DEFAULT_PROFILES = (
    WorkloadProfile("swe_bench", 0.5, 10.9, 2.1, 0.925, 3.550, 70126.0, 1.5),
    WorkloadProfile("bfcl_web", 0.5, 6.3, 2.3, 1.923, 2.133, 93256.0, 7.3),
)


@dataclass(frozen=True)
class Config:
    seed: int = 1
    sim_time: float = 1800.0      # new tasks are started only before this time
    warmup: float = 120.0         # tasks started before this are not measured
    drain_time: float = 1800.0    # mobility horizon after sim_time so running tasks can finish

    # ---------------- topology ----------------
    grid_nx: int = 6              # 6x6 fog nodes (assumption: area large enough for multi-hop moves)
    grid_ny: int = 6
    cell_size: float = 300.0      # m, inter-site distance D_bs = 300 m [S1]
    street_spacing: float = 200.0 # m, Manhattan block length 200 m [S8]
    street_offset: float = 50.0   # m, keeps streets off cell boundaries (geometry only)
    backhaul_gbps: float = 4.5    # Gbps per link, ctHO default [S1]; sweep 0.3 [S2] .. 10
    hop_latency_s: float = 0.001  # assumption (fibre + switch per hop); low impact
    cloud_rtt_s: float = 0.0      # tool durations [S5] are end-to-end measurements already
    max_detour_hops: int = 0      # hard handover as in ctHO [S1]; 1 = detour allowed (Pallas [S2])
    contention_aware_split: bool = True  # hybrid split uses the fair-share rate actually available [S1]
    stage_replicas_in_cpu: bool = True   # proactive replicas never take GPU space others are queued for

    # ---------------- mobility ----------------
    n_users: int = 144            # 4 users per cell = ctHO default K=4 [S1]
    mobility: str = "manhattan"   # "manhattan" (3GPP TR 25.942 grid) or "trace" (SUMO traces on a real map)
    trace_file: str = ""          # CSV t,veh,x,y,speed from sumo_traces/make_sumo_traces.py
    trace_ho_hyst_m: float = 20.0 # handover hysteresis: switch once 20 m inside the new cell (assumption)
    trace_t0: float = 250.0       # trace time that maps to simulation time 0 (after vehicle insertion)
    speed_mean: float = 13.9      # m/s = 50 km/h urban limit; sweep includes ctHO's 20 m/s [S1]
    speed_sd: float = 2.0         # assumption
    speed_min: float = 5.0
    block_speed_jitter: float = 0.2  # assumption
    p_straight: float = 0.5       # Manhattan model [S8]
    p_left: float = 0.25
    p_right: float = 0.25
    p_stop: float = 0.656         # P(red) = 1 - 31/90: SUMO default signal, 90 s cycle, 31 s green [S9]
    stop_min: float = 0.0
    stop_max: float = 59.0        # wait ~ U(0, 90-31) s [S9]

    # ---------------- model / hardware (Qwen2.5-7B on A100-40GB) ----------------
    kv_bytes_per_token: int = 57344   # 2*28 layers*4 KV heads*128*2 B = 458,752 bit [S1]
    prefill_tps: float = 10608.0      # 1/a, a = 9.4267e-5 s/token [S1]
    prefill_overhead_s: float = 0.0024  # b = 2.4e-3 s per prefill batch [S1]
    prefill_quad_s: float = 0.0       # c in p = x/tps + c*((o+x)^2-o^2) + b (attention); 0 = ctHO's linear model
    decode_agg_tps: float = 2091.0    # vLLM, A100-40GB, Qwen2.5-7B, 50 concurrent [S10]
    decode_req_tps: float = 52.8      # 1/TPOT, median TPOT 18.94 ms in the same run [S10]
    gpu_kv_gb: float = 18.0           # 40 GB * 0.9 (vLLM default util.) - 15.2 GB weights - ~2.8 GB act.
    cpu_kv_gb: float = 64.0           # assumption (host DRAM pool for offload)
    pcie_gbps: float = 200.0          # 25 GB/s effective of PCIe 4.0 x16 (32 GB/s)
    kv_serialize_GBps: float = 0.0   # source-side KV extraction rate (0 = streamed at line rate, e.g. GPU-direct)

    # ---------------- agent workload ----------------
    profiles: tuple = DEFAULT_PROFILES
    sys_tokens_min: int = 1500        # system prompt + tool schemas (assumption, mean 2.5k)
    sys_tokens_max: int = 3500
    query_tokens_min: int = 50
    query_tokens_max: int = 300
    out_tokens_sigma: float = 0.5     # dispersion around the profile mean (assumption)
    append_tokens_sigma: float = 0.7  # dispersion around the profile mean (assumption)
    max_ctx: int = 131072             # Qwen2.5-7B with YaRN supports 128K
    p_local_tool: float = 0.5         # share of tool calls hosted on the local fog node (scenario assumption)
    local_round_trips: int = 2
    think_mean_s: float = 20.0        # idle time between tasks of one user (load knob; swept via n_users)

    # ---------------- predictors ----------------
    tool_pred_mode: str = "noisy"     # "noisy": log-error N(0, sigma); "type": per-tool median only
    tool_pred_sigma: float = 0.35     # swept 0.1 .. 1.5 in experiment "toolpred"
    conformal_alpha: float = 0.1      # 90 % target coverage (standard choice)
    mob_rollouts: int = 32
    mob_horizon_s: float = 120.0
    calib_samples: int = 3000

    # ---------------- policy parameters ----------------
    twm_eval_period: float = 0.5
    twm_k: int = 2
    twm_lambda_s_per_gb: float = 0.3  # knee of the Pareto curve; full sweep in experiment "lambda"
    twm_decode_prefetch: bool = True  # also prefetch during decode when a HO is predicted (idea of Pallas [S2])
    twm_gpu_backlog_s: float = 0.5    # TWM-C: destination GPU counts as congested above this prefill backlog
    pallas_tick: float = 1.0
    pallas_margin: float = 0.5
    continuum_ttl_cap: float = 20.0
    mori_offload_thr: float = 2.0     # MORI's short/long threshold of 2 s [S6]

    @property
    def tools(self):
        """Tool types derived from the workload profiles (local + remote variant each)."""
        out = []
        for p in self.profiles:
            med, sig = lognormal_from_mean_sd(p.tool_mean_s, p.tool_sd_s)
            out.append(ToolType(p.name + "_local", p.weight * self.p_local_tool, med, sig, True,
                                self.local_round_trips))
            out.append(ToolType(p.name + "_remote", p.weight * (1 - self.p_local_tool), med, sig, False))
        return tuple(out)

    def with_(self, **kw):
        return replace(self, **kw)

    def key(self, fields=None):
        d = asdict(self)
        if fields is not None:
            d = {k: d[k] for k in fields}
        s = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha1(s.encode()).hexdigest()[:16]


MOBILITY_FIELDS = (
    "grid_nx", "grid_ny", "cell_size", "street_spacing", "street_offset",
    "speed_mean", "speed_sd", "speed_min", "block_speed_jitter",
    "p_straight", "p_left", "p_right", "p_stop", "stop_min", "stop_max",
    "mob_rollouts", "mob_horizon_s", "calib_samples", "conformal_alpha", "seed",
    "mobility", "trace_file", "trace_ho_hyst_m", "trace_t0",
)

SOURCES = {
    "S1": "S. Lee, J. Park, C. Zheng, H. Park, 'Low-Latency Edge LLM Handover via Joint KV Cache "
          "Transfer and Token Prefill' (ctHO), arXiv:2603.28018, 2026 — simulation parameters.",
    "S2": "'Pallas: A Proactive KV Cache Migration Framework for LLM Inference in AI-RAN', "
          "arXiv:2608.16477, 2026 — 100-500 Mbps inter-gNB links, RTX A6000 testbed.",
    "S3": "M. Kim et al., 'ImpactHO: Importance-Aware KV Cache Transfer for Multi-User Edge LLM "
          "Handover', arXiv:2608.10545, 2026 — 500 ms transfer window.",
    "S5": "'Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache "
          "Time-to-Live', arXiv:2511.02230 — Table 2 (SWE-Bench, BFCL v4 traces).",
    "S6": "'Idleness is Relative: Exploiting Tool-Call Idle Windows for Offloading in Agentic "
          "Systems with MORI', arXiv:2606.00866, 2026 — 87% of tool calls < 2 s, long-call p99 ~20 s.",
    "S7": "'Agentic AI Workload Characteristics', arXiv:2605.26297, 2026 — append-to-output ratio "
          "1.5-7.3, LLM time 71-98% of runtime, SWE-bench Pro context 68.7K-80.1K tokens/task.",
    "S8": "3GPP TR 25.942, Sec. 6.1.3.1 — Manhattan grid: 200 m blocks, P(straight)=0.5, "
          "P(left)=P(right)=0.25.",
    "S9": "Eclipse SUMO documentation, 'Traffic Lights' — default fixed program, 90 s cycle, 31 s green.",
    "S10": "Database Mart, 'vLLM GPU Benchmark: A100 40GB' — Qwen2.5-7B-Instruct, 50 concurrent "
           "requests: 2091.15 output tok/s, median TPOT 18.94 ms.",
}
