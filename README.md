# FogAgentSim

A discrete-event simulator for **live migration of LLM-agent state in a fog-computing network**.
A mobile user runs an LLM agent whose working memory (the KV cache) lives on the fog node that
serves the user. When the vehicle crosses a cell boundary, the state has to follow it, or the next
LLM step stalls. FogAgentSim compares state-migration policies under identical mobility, workload
and physical cost models.

The simulator implements **TWM (Tool-Window Migration)**, which moves KV state during the idle
window of a tool call, guided by conformal predictions of the next handover and of the tool
duration, and compares it with re-implementations of published baselines in the same simulator.

> **Status:** the code accompanies a research paper that is under review. The paper's citation will be added here once it is published.

---

## Contents

- [Quick start](#quick-start)
- [Installation](#installation)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Model](#model)
- [Policies](#policies)
- [Metrics](#metrics)
- [Real road network (SUMO)](#real-road-network-sumo)
- [Measured GPU parameters (optional)](#measured-gpu-parameters-optional)
- [Tests](#tests)
- [Limitations](#limitations)
- [License](#license)

---

## Quick start

```bash
pip install -r requirements.txt
python demo_one_run.py              # about one minute; prints one row per policy
python -m pytest -q tests           # 15 correctness tests
```

Run a single scenario from Python:

```python
from fogsim import Config, run_one

result = run_one(Config(backhaul_gbps=1.0, seed=3), "TWM")
print(result["sit_mean"], result["sit_p99"], result["net_GB"])
```

Available policy names: `Recompute`, `ReactiveKV`, `ctHO`, `ctHO+Sync`, `Pallas`, `Pallas+Stream`,
`Continuum`, `MORI`, `TWM`, `TWM-Point`, `TWM-noTool`, `TWM-noDecode`, `TWM-K1`, `TWM-noC`,
`Clairvoyant`, `TWM-SyncOnly` (alias of `ctHO+Sync`).

Scripted sweeps with the lighter runner:

```bash
python run_experiments.py --quick                      # 3 seeds, 900 s simulated
python run_experiments.py --only main bandwidth --jobs 8
python run_experiments.py --seeds 5 --sim-time 1800    # full-length setting (not the paper's seed protocol; use run_r2.py for that)
```

Outputs go to `results/<experiment>/` (`raw.csv`, `summary.csv`, figures) and `results/REPORT.md`.

## Installation

Python 3.9 or newer. The simulator core uses only the standard library.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`numpy` is needed only for trace-driven mobility; `matplotlib` only for figures; `pytest` only for the tests.

**Spyder:** open `demo_one_run.py` or `run_in_spyder.py` and press F5. Both change the working
directory to the repository folder. `run_in_spyder.py` has a `MODE` setting (`"test"`, `"quick"`, `"full"`).

## Reproducing the paper

```bash
python run_r2.py                       # all paper experiments (resumable; long-running)
python run_r2.py main ablation         # selected experiments
python make_paper_tables.py            # LaTeX tables and PDF figures -> paper_tables/
```

`run_r2.py` appends every finished run to `results_r2/<experiment>/runs.jsonl`, so an interrupted
run can be restarted and finished runs are skipped. It uses two worker processes. Set the
`FOGSIM_OUT` environment variable to change the output folder. `make_paper_tables.py` reads
`results_r2/` and writes to `PAPER_OUT` (default `./paper_tables`).

| Experiment | What varies | Seeds |
|---|---|---|
| `tune_lambda` | bandwidth price λ, on held-out seeds 101–105 (the value used in the paper was chosen here) | 5 |
| `main` | all policies at the default setting | 10 |
| `ablation` | TWM without one mechanism at a time | 10 |
| `bandwidth` | backhaul 0.3–10 Gbps per link | 10 |
| `toolpred` | tool-duration predictor error σ, and per-tool median predictor | 10 |
| `lambda` | λ from 0 to 3 s/GB (Pareto trade-off) | 10 |
| `speed` | mean vehicle speed 8–28 m/s | 5 |
| `memory` | GPU KV memory 5, 8, 18 GB | 5 |
| `detour` | hop budget after handover (0, 1, 2, unlimited) | 5 |
| `localtool` | share of tool calls hosted locally (0, 0.5, 1) | 5 |
| `serialize` | KV serialization throughput | 5 |
| `loadsat`, `loadsat_noc` | load from 4 to 24 agents per node | 5 |
| `quad` | quadratic (attention) prefill term | 10 |
| `gpubound` | prefill speed of a laptop-class GPU | 5 |
| `trace` | SUMO vehicle traces on a real road network (needs trace files, see below) | 4 × 3 |

`run_experiments.py` is a lighter sweep runner with its own experiment list and seed counts; it does
not reproduce the paper's tables. Use `run_r2.py` and `make_paper_tables.py` for that.

## Repository layout

```
fogsim/
  config.py      all parameters, with source tags [S1]–[S10] (see the SOURCES list)
  engine.py      discrete-event engine and fluid max-min bandwidth sharing
  mobility.py    Manhattan mobility, cell geometry, exact handover times
  tracemob.py    trace-driven mobility (SUMO FCD traces), empirical predictor
  workload.py    agent workload: prefill, decode, tool calls, final step
  predictors.py  Monte-Carlo mobility predictor, tool-duration predictor, conformal calibration
  sim.py         nodes, GPU/CPU memory, KV copies (transfer, prefill, hybrid), agent execution
  policies.py    TWM and all baselines
  runner.py      run_one(), calibration cache
  parallel.py    worker entry point for multiprocessing
run_experiments.py   parameter sweeps with CSV, figures and REPORT.md
run_r2.py            resumable runner for the paper's experiments
make_paper_tables.py LaTeX tables and figures from results_r2/
plot.py, analyze.py  figure and report helpers used by run_experiments.py
demo_one_run.py      one-minute comparison of all policies
run_in_spyder.py     Spyder entry point for run_experiments.py
sumo_traces/         SUMO trace generator (make_sumo_traces.py)
testbed/             optional GPU measurements with llama.cpp (see below)
tests/test_sim.py    correctness tests
```

## Model

Parameters are taken from published measurements where available. The source tags refer to the
`SOURCES` list in `fogsim/config.py`. The defaults are the operating point of ctHO [S1]
(Qwen2.5-7B on an A100-40GB class GPU).

| Quantity | Default | Basis |
|---|---|---|
| Model / KV size | Qwen2.5-7B, 57,344 B per token | [S1] |
| Prefill time | `p(L) = a·L + b`, a = 9.43e-5 s/token, b = 2.4 ms | [S1] |
| Decode | 52.8 tok/s per request | vLLM measurements [S10] |
| GPU KV memory | 18 GB per node, plus 64 GB CPU memory | derived |
| PCIe (GPU↔CPU) | 25 GB/s | PCIe 4.0 ×16 |
| Backhaul | 4.5 Gbps per link (sweep 0.3–10) | [S1], [S2] |
| Node spacing | 300 m, 6×6 grid, XY routing, 1 ms per hop | [S1] |
| Users | 144 (4 per cell) | [S1] |
| Vehicle speed | 13.9 m/s mean (sweep 8–28) | urban limit |
| Road blocks and turns | 200 m blocks; straight 0.5, left 0.25, right 0.25 | 3GPP TR 25.942 [S8] |
| Traffic lights | stop probability 0.656, wait U(0, 59) s | SUMO defaults [S9] |
| Agent workload | SWE: 10.9 steps, 0.925 s tool time, 70K tokens; BFCL: 6.3 steps, 1.92 s, 93K tokens | [S5] |
| Tool calls on the local node | 50% | scenario assumption |
| Tool-duration predictor error σ | 0.35 (sweep 0.1–1.5) | assumption, swept |

Key mechanisms:

- **Node communication.** Every link is bidirectional with fair sharing; the bandwidth available to
  a transfer is its max-min share of the bottleneck link.
- **KV prefix property.** The KV cache only grows, so the first *m* tokens of a copy form a valid
  prefix. A node can complete a partial copy by `transfer` (fetch the missing part), `prefill`
  (recompute it locally) or `hybrid` (both in parallel, split so that both finish together).
- **Execution.** A step runs only when its full KV cache is on the GPU. GPU work (agent steps,
  recovery prefill, replica prefill) shares one GPU per node.
- **Handover.** The handover instant is computed exactly from the trajectory. By default
  (`max_detour_hops = 0`), the next LLM step must run on the node the vehicle is connected to.

## Policies

Baselines are **re-implementations of the core mechanism** of each published method inside this
simulator. They are not the authors' code.

| Name | Mechanism |
|---|---|
| `Recompute` | After a handover the whole context is recomputed on the new node. |
| `ReactiveKV` | At handover the whole KV cache is transferred to the new node (live migration). |
| `ctHO` | At handover, recovery by `hybrid` (transfer and prefill in parallel, optimal split). |
| `ctHO+Sync` | `ctHO` plus completion of the copy in the tool window after a handover. Agent-aware. |
| `Pallas` | Predictive prefix copy to the predicted target during decode. Ignores tool windows. |
| `Pallas+Stream` | `Pallas` plus streaming of new KV blocks each step and tool-window completion. Agent-aware. |
| `Continuum` | Tool-aware: pins KV in GPU memory for the predicted tool duration. Reactive for mobility. |
| `MORI` | Tool-aware: moves KV of long tool calls to CPU memory. Reactive for mobility. |
| `TWM` | Proposed method (below). |
| `TWM-Point` | Ablation: point predictions instead of conformal sets and intervals. |
| `TWM-noTool` / `TWM-noDecode` / `TWM-K1` / `TWM-noC` | Ablations: no tool-window decisions / no decode-phase prefetch / hedging K=1 / no compute-aware copy method. |
| `Clairvoyant` | Reference with full knowledge of future handovers and tool durations. A heuristic reference, **not** the offline optimum. |

### TWM

TWM has two parts.

1. **Decisions during a tool window.** Every `twm_eval_period` seconds (default 0.5 s) during a tool call:
   - If the user has already moved away from the node that holds the state, the state is copied to
     the current node within this window.
   - A conformal set of likely destination nodes (coverage 1−α, α = 0.1) and conformal intervals for
     the handover time and the tool duration are computed.
   - For each candidate destination, the expected saving is
     `E[(τ − (T − H))⁺ − (τ − T)⁺]`, the stall avoided by copying now compared with reacting later.
     A copy is started if the saving exceeds `λ · volume(GB) · P(copy not needed)`, for at most `K`
     destinations (`twm_k = 2`; λ = `twm_lambda_s_per_gb` = 0.3 s/GB, chosen on held-out seeds).
   - Copies are evicted by a Belady-style rule using predicted next use.
2. **Decode-phase prefetch.** If the conformal set says a handover may occur within the time needed
   to rebuild the context, the stable prefix is sent to the candidate nodes, under the same
   saving-versus-cost rule.

Copy method: if the destination GPU has a prefill backlog above 0.5 s and the transfer meets the
20th-percentile deadline, the copy is transfer-only; otherwise it is hybrid.

The mobility and tool-duration predictors are calibrated on samples drawn from a separate random
stream (`seed + 777`), so the evaluation trajectories are not used for calibration. Calibration results
are cached in `.cache/` (created automatically; safe to delete).

## Metrics

Each run writes one row to `raw.csv`. The main columns:

| Column | Meaning |
|---|---|
| `sit_mean`, `sit_p95`, `sit_p99` | **Service interruption time**: wait from tool return to the next step, for steps that run on a different node than the previous step. |
| `sit_zero_frac` | Fraction of these steps with no wait. |
| `sit_state_mean`, `sit_mem_mean` | Split of the wait into state-transfer wait (controlled by the policy) and GPU-memory wait (shared by all policies). |
| `interrupt_per_task_s` | Total handover-induced interruption per task. |
| `moved_tasks_uninterrupted_frac` | Fraction of tasks that changed cell but had no interruption. |
| `stall_mean`, `stall_p99` | As `sit_*`, over all resumptions. |
| `jct_mean`, `jct_p95` | Task completion time. |
| `net_GB`, `byte_hops_GB` | Backhaul traffic and traffic × hops. |
| `wasted_GB` | Traffic of copies that were never used. |
| `replica_prefill_Mtok`, `recovery_prefill_Mtok` | Extra GPU prefill for replication and recovery. |
| `pcie_GB`, `mem_wait_s`, `drops` | Memory costs. |
| `ho_in_tool_frac` | Fraction of handovers that happened during a tool call. |
| `unfinished_agents` | Should always be zero (deadlock check). |

`summary.csv` reports mean ± 95% t-interval over seeds. For claims of improvement over a baseline,
use the paired-by-seed differences (same seed, same mobility and workload; this is how
`make_paper_tables.py` computes its comparisons).

## Real road network (SUMO)

The default mobility is a Manhattan grid. The `trace` experiment instead uses vehicle positions from
a SUMO microscopic simulation of a real road network, with a predictor learned from the traces.

```bash
# Monaco network (MoST scenario); downloads the network from GitHub
python sumo_traces/make_sumo_traces.py --monaco --seed 42 --work sumo_work/w42 --out sumo_traces/monaco_s42.csv
python sumo_traces/make_sumo_traces.py --monaco --seed 43 --work sumo_work/w43 --out sumo_traces/monaco_s43.csv
python sumo_traces/make_sumo_traces.py --monaco --seed 44 --work sumo_work/w44 --out sumo_traces/monaco_s44.csv
```

Requirements: SUMO ≥ 1.15 (`pip install eclipse-sumo`, or the installer from eclipse.dev/sumo) and
`SUMO_HOME` set if the `sumo` Python package is not used. The trace files are not included in the
repository; generate them as above. Other maps: `--osm map.osm` (an OpenStreetMap export) or
`--net existing.net.xml`. Use `--demo` for a synthetic network as a self-test.

The MoST network and scenario are distributed under the GPL-3.0 license by their authors
(github.com/lcodeca/MoSTScenario). Generated traces are derived from it; check that license before
redistributing them.

Trace-based runs can also be started directly:

```bash
FOGSIM_TRACE=sumo_traces/monaco_s42.csv python run_experiments.py --only trace
```

## Measured GPU parameters (optional)

`testbed/` measures the state-movement parameters on a real GPU with `llama.cpp`
(`llama-server`, CUDA build) and models pulled with Ollama. It measures prefill time, KV bytes per
token, state save/restore speed, and the exactness of restored state.

```bash
cd testbed
# set LLAMA_SERVER to the llama-server executable if it is not on PATH
python run_testbed.py                  # writes testbed/testbed_results/summary.json
python run_testbed_sim.py              # reruns the main comparison with the measured parameters
```

`run_testbed.py` needs a CUDA-capable GPU and the models listed in `MODELS` (Ollama names such as
`qwen2.5:7b`). Edit the SETTINGS block at the top of the file. `run_testbed_sim.py` reads the summary
file and writes to `results_testbed/`. Measured results from one laptop are not included.

## Tests

```bash
python -m pytest -q tests
```

The tests cover: max-min sharing against analytic values; conformal coverage of the predictors; common
random numbers across policies; exact stall formulas for single-user Recompute and ReactiveKV; no
deadlock and zero memory at the end of runs (including memory shortage and detour); the trace-workload
statistics; the decomposition of SIT into state and memory waits; the bandwidth estimate; determinism
of runs; and that the Clairvoyant reference is not worse than TWM.

## Limitations

- Prefill cost is linear in the number of tokens by default; the quadratic attention term is available
  (`prefill_quad_s`) and is used in the paper's sensitivity runs. Decode speed does not depend on context length.
- GPU-to-CPU eviction is treated as overlapped and takes no time; CPU-to-GPU restore takes time.
- Cells are geometric; radio hysteresis and wireless link errors are not modelled.
- Background backhaul traffic is zero. Policies estimate the fair share of the bottleneck link.
- Baselines are re-implementations of the core mechanisms in this simulator, not the authors' code.
- `Clairvoyant` is a heuristic reference with full information, not an offline optimum.
- The theory in the paper (bounds on the gap to the oracle and robustness) is not implemented as code; the code implements the algorithm.
- The SUMO traces are from one road network, and tool-call durations come from published statistics, not from a measured agent trace.

## License

To be decided by the authors. Until a license file is added, all rights are reserved by the authors.
