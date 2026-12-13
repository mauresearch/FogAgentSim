"""Figures from results/<exp>/summary.csv.  Usage: python plot.py [results_dir]"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour follows the policy (same colour in every figure). Proposed = blue.
COLORS = {
    "TWM": "#2a78d6", "ctHO": "#eb6834", "Pallas": "#1baf7a", "ReactiveKV": "#eda100",
    "Recompute": "#e87ba4", "Continuum": "#008300", "MORI": "#6250d6", "TWM-Point": "#e34948",
    "Clairvoyant": "#6b6a66",
}
MARKERS = {"TWM": "o", "ctHO": "s", "Pallas": "^", "ReactiveKV": "D", "Recompute": "v",
           "Continuum": "P", "MORI": "X", "TWM-Point": "o", "Clairvoyant": None}
LABEL = {"TWM": "TWM (proposed)", "TWM-Point": "TWM-Point (ablation)", "Clairvoyant": "Clairvoyant (reference)"}
ORDER = ["TWM", "TWM-Point", "ctHO", "Pallas", "ReactiveKV", "Recompute", "Continuum", "MORI", "Clairvoyant"]
LINE_POLICIES = ["TWM", "ctHO", "Pallas", "ReactiveKV", "Recompute", "Clairvoyant"]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

XLABELS = {
    "bandwidth": "Backhaul bandwidth per link (Gbps)", "speed": "Mean vehicle speed (m/s)",
    "load": "Number of mobile agents", "memory": "GPU memory for KV cache per node (GB)",
    "toolpred": "Tool-duration predictor log-error std (σ)", "detour": "Max detour hops after handover",
}


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "policy":
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def save(fig, d, name):
    fig.savefig(os.path.join(d, name + ".png"))
    fig.savefig(os.path.join(d, name + ".pdf"))
    plt.close(fig)


def bar(rows, metric, xlabel, d, name, scale=1.0):
    rows = sorted([r for r in rows if not math.isnan(r[metric]) and not r.get("unstable_runs")],
                  key=lambda r: ORDER.index(r["policy"]) if r["policy"] in ORDER else 99)
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 0.9))
    names = [LABEL.get(r["policy"], r["policy"]) for r in rows]
    vals = [r[metric] * scale for r in rows]
    cis = [r.get(metric + "_ci", 0.0) * scale for r in rows]
    y = range(len(rows))
    ax.barh(list(y), vals, xerr=cis, height=0.62, color=[COLORS.get(r["policy"], "#888") for r in rows],
            error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2}, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    for yy, v, e in zip(y, vals, cis):
        txt = f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"
        ax.text(v + (e if e == e else 0), yy, "  " + txt, va="center", ha="left", color=INK2, fontsize=8)
    ax.set_xlim(0, max(v + (e if e == e else 0) for v, e in zip(vals, cis)) * 1.18)
    save(fig, d, name)


def lines(rows, metric, ylabel, d, name, xlabel, policies=LINE_POLICIES, logy=False, scale=1.0, logx=False):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    dropped = []
    for p in policies:
        allr = sorted([r for r in rows if r["policy"] == p], key=lambda r: r["x"])
        rs = [r for r in allr if not r.get("unstable_runs")]
        dropped += [(p, r["x"]) for r in allr if r.get("unstable_runs")]
        if not rs:
            continue
        xs = [r["x"] for r in rs]
        ys = [r[metric] * scale for r in rs]
        es = [r.get(metric + "_ci", 0.0) * scale for r in rs]
        ref = p == "Clairvoyant"
        ax.errorbar(xs, ys, yerr=es, label=LABEL.get(p, p), color=COLORS.get(p, "#888"),
                    lw=2, ls="--" if ref else "-", marker=MARKERS.get(p) or "", ms=6,
                    capsize=2, elinewidth=1, zorder=3 if p == "TWM" else 2)
    if logy:
        ax.set_yscale("log")
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(sorted({r["x"] for r in rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=8, frameon=True, framealpha=0.92, edgecolor="none")
    if dropped:
        by = {}
        for p, x in dropped:
            by.setdefault(f"{x:g}", []).append(p)
        note = "; ".join(f"x={x}: {', '.join(ps)}" for x, ps in by.items())
        fig.text(0.01, -0.07, "Unstable (queues never drain), not plotted — " + note, fontsize=7, color=INK2)
    save(fig, d, name)


def pareto(rows_lambda, rows_main, d):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for p in ("TWM", "TWM-Point"):
        rs = sorted([r for r in rows_lambda if r["policy"] == p], key=lambda r: r["x"])
        if not rs:
            continue
        ax.plot([r["net_GB"] for r in rs], [r["sit_mean"] * 1000 for r in rs], color=COLORS[p], lw=2,
                marker="o", ms=6, label=LABEL.get(p, p))
        if p == "TWM":
            for r in (rs[0], rs[-1]):
                ax.annotate(f"λ={r['x']:g}", (r["net_GB"], r["sit_mean"] * 1000), textcoords="offset points",
                            xytext=(6, 6), fontsize=8, color=COLORS["TWM"])
    for r in rows_main or []:
        p = r["policy"]
        if p in ("TWM", "TWM-Point", "Continuum", "MORI"):
            continue
        ax.scatter([r["net_GB"]], [r["sit_mean"] * 1000], s=90 if p == "Clairvoyant" else 48,
                   color=COLORS.get(p, "#888"), marker=MARKERS.get(p) or "*", zorder=3,
                   edgecolor="white", linewidth=1)
        off, ha = ((-8, -4), "right") if p == "Clairvoyant" else ((6, -3), "left")
        ax.annotate(LABEL.get(p, p), (r["net_GB"], r["sit_mean"] * 1000), textcoords="offset points",
                    xytext=off, fontsize=8, color=INK2, ha=ha)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Backhaul traffic (GB, whole run)")
    ax.set_ylabel("Mean service interruption per migrated resume (ms)")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, d, "pareto_stall_vs_traffic")


def plot_all(out="results", names=None):
    if not os.path.isdir(out):
        return
    names = names or [n for n in os.listdir(out) if os.path.isdir(os.path.join(out, n))]
    main_rows = None
    if os.path.exists(os.path.join(out, "main", "summary.csv")):
        main_rows = read(os.path.join(out, "main", "summary.csv"))
    for exp in names:
        d = os.path.join(out, exp)
        path = os.path.join(d, "summary.csv")
        if not os.path.exists(path):
            continue
        rows = read(path)
        if exp == "main":
            bar(rows, "sit_mean", "Mean service interruption per migrated resume (ms)", d, "main_sit_mean", 1000)
            bar(rows, "sit_p95", "95th-percentile service interruption (ms)", d, "main_sit_p95", 1000)
            bar(rows, "sit_zero_frac", "Migrated resumes with zero interruption (%)", d, "main_sit_zero", 100)
            bar(rows, "net_GB", "Backhaul traffic (GB, whole run)", d, "main_network")
            bar(rows, "wasted_GB", "Wasted backhaul traffic (GB)", d, "main_wasted")
            bar(rows, "jct_mean", "Mean task completion time (s)", d, "main_jct")
            if "interrupt_per_task_s" in rows[0]:
                bar(rows, "interrupt_per_task_s", "Handover-induced interruption per task (ms)", d,
                    "main_interrupt_per_task", 1000)
                bar(rows, "moved_tasks_uninterrupted_frac",
                    "Tasks that crossed a cell yet saw no interruption (%)", d, "main_uninterrupted_tasks", 100)
                bar(rows, "sit_state_mean", "Mean wait for KV state per migrated resume (ms)", d,
                    "main_state_wait", 1000)
        elif exp in ("ablation", "trace") or exp.startswith("testbed"):
            bar(rows, "sit_mean", "Mean service interruption per migrated resume (ms)", d, exp + "_sit_mean", 1000)
            bar(rows, "sit_p99", "99th-percentile service interruption (ms)", d, exp + "_sit_p99", 1000)
        elif exp == "lambda":
            pareto(rows, main_rows, d)
        else:
            xl = XLABELS.get(exp, exp)
            pols = ["TWM", "TWM-Point", "ctHO", "Pallas", "Clairvoyant"] if exp == "toolpred" else LINE_POLICIES
            logx = exp == "bandwidth"
            lines(rows, "sit_mean", "Mean service interruption (ms)", d, f"{exp}_sit_mean", xl, pols, True, 1000, logx)
            lines(rows, "sit_p95", "95th-percentile service interruption (ms)", d, f"{exp}_sit_p95", xl, pols, True, 1000, logx)
            lines(rows, "net_GB", "Backhaul traffic (GB)", d, f"{exp}_network", xl, pols, False, 1.0, logx)
            if exp == "memory" and "sit_state_mean" in rows[0]:
                lines(rows, "sit_state_mean", "Wait for KV state (migration part, ms)", d,
                      f"{exp}_state_wait", xl, pols, True, 1000)
                lines(rows, "sit_mem_mean", "Wait for GPU memory (capacity part, ms)", d,
                      f"{exp}_memory_wait", xl, pols, False, 1000)
            if exp in ("memory", "load"):
                lines(rows, "jct_mean", "Mean task completion time (s)", d, f"{exp}_jct", xl,
                      pols + ["Continuum", "MORI"], False, 1.0)


if __name__ == "__main__":
    plot_all(sys.argv[1] if len(sys.argv) > 1 else "results")
