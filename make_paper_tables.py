"""Build the LaTeX tables and PDF figures of the paper from results_r2/.

Reads  results_r2/<experiment>/raw.csv  (written by run_r2.py), computes paired-by-seed
differences with 95% t-intervals, and writes LaTeX fragments and figures to the folder
given by the PAPER_OUT environment variable (default: ./paper_tables).

    python make_paper_tables.py all        # or name individual builders, e.g. t_main
"""
import csv
import math
import os
import statistics as S
import sys

R2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_r2")
PAPER = os.environ.get("PAPER_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_tables"))
os.makedirs(os.path.join(PAPER, "figs"), exist_ok=True)
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 11: 2.201}
LABEL = {"TWM": r"\textbf{TWM (proposed)}", "TWM-Point": "TWM-Point (ablation)", "ctHO+Sync": "ctHO+Sync (agent-aware)",
         "Pallas+Stream": "Pallas+Stream (agent-aware)", "Pallas": r"Pallas~\cite{pallas}", "ctHO": r"ctHO~\cite{ctho}",
         "ReactiveKV": "Reactive KV transfer", "Continuum": r"Continuum~\cite{continuum}$^\ddagger$",
         "MORI": r"MORI~\cite{mori}", "Recompute": "Recompute", "Clairvoyant": "Oracle (reference)",
         "TWM-noTool": r"$-$ predictive tool-window decisions", "TWM-noDecode": r"$-$ decode-phase prefetch",
         "TWM-K1": r"$-$ hedging ($K=1$)", "TWM-noC": r"$-$ compute-aware method", }


def load(exp):
    p = os.path.join(R2, exp, "raw.csv")
    rows = list(csv.DictReader(open(p)))
    by = {}
    for r in rows:
        by.setdefault((r["x"], r["policy"]), {})[int(r["seed"])] = r
    return by


def ci(v):
    n = len(v)
    return T.get(n - 1, 1.96) * S.stdev(v) / math.sqrt(n) if n > 1 else 0.0


def col(d, k, scale=1.0):
    return [float(d[s][k]) * scale for s in sorted(d)]


def mean(d, k, scale=1.0):
    return S.fmean(col(d, k, scale))


def red(a, b, k="sit_mean"):
    """paired % reduction of a relative to b"""
    ss = sorted(set(a) & set(b))
    v = [100 * (1 - float(a[s][k]) / float(b[s][k])) for s in ss]
    return S.fmean(v), ci(v)


def diff(a, b, k="sit_mean", scale=1000.0):
    ss = sorted(set(a) & set(b))
    v = [(float(a[s][k]) - float(b[s][k])) * scale for s in ss]
    return S.fmean(v), ci(v)


def unstable(d):
    return any(float(d[s].get("unfinished_agents") or 0) > 0 for s in d)


def write(name, text):
    with open(os.path.join(PAPER, name), "w") as f:
        f.write(text)
    print("wrote", name)


def t_main():
    by = load("main")
    order = ["TWM", "TWM-Point", "Pallas+Stream", "ctHO+Sync", "Pallas", "ctHO", "ReactiveKV", "Continuum", "MORI",
             "Recompute", "Clairvoyant"]
    L = [r"% results_r2/main (10 seeds x 1800 s). Mean +- 95% CI over seeds.",
         r"\begin{table*}[t]\centering",
         r"\caption{Service interruption time (SIT) per migrated resume, user-level impact and cost (4.5\,Gbps, 144 agents, 36 fog nodes, 10 seeds). \emph{Agent-aware} baselines complete the copy in the tool window (\cref{sec:eval:method}).}\label{tab:main}",
         r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrr}\hline",
         r"Method & Mean SIT (ms) & P95 (ms) & P99 (ms) & SIT$>$100\,ms (\%) & Uninterrupted tasks$^\dagger$ (\%) & Backhaul (GB) & Extra prefill (M tok)\\\hline"]
    for i, p in enumerate(order):
        d = by[("default", p)]
        pre = mean(d, "replica_prefill_Mtok") + mean(d, "recovery_prefill_Mtok")
        L.append(f"{LABEL[p]} & {mean(d,'sit_mean',1000):.1f} $\\pm$ {ci(col(d,'sit_mean',1000)):.1f} & {mean(d,'sit_p95',1000):.0f} & "
                 f"{mean(d,'sit_p99',1000):.0f} & {mean(d,'sit_gt100_frac',100):.1f} & {mean(d,'moved_tasks_uninterrupted_frac',100):.1f} & "
                 f"{mean(d,'net_GB'):.0f} & {pre:.1f}\\\\" + (r"\hline" if p in ("TWM-Point", "ctHO+Sync", "Recompute") else ""))
    L += [r"\hline\end{tabular}}",
          r"\par\smallskip{\footnotesize $^\dagger$Share of tasks that crossed at least one cell boundary yet experienced no interruption. $^\ddagger$Identical to reactive transfer at this memory size (pinning never alters an eviction).}",
          r"\end{table*}", ""]
    write("tables_main.tex", "\n".join(L))
    t = by[("default", "TWM")]
    for b in ("ctHO+Sync", "Pallas+Stream", "ctHO", "Pallas", "TWM-Point"):
        print("TWM vs", b, "mean", [round(v, 1) for v in red(t, by[("default", b)])],
              "p99", [round(v, 1) for v in red(t, by[("default", b)], "sit_p99")],
              "BH", [round(v, 1) for v in red(by[("default", b)], t, "net_GB")],
              "jct ms", [round(v, 1) for v in diff(t, by[("default", b)], "jct_mean")])
    print("gap oracle", diff(t, by[("default", "Clairvoyant")]))
    print("epoch coverage dest/time", mean(t, "ep_cov_dest"), mean(t, "ep_cov_time"), "prune miss", mean(t, "ep_pruned_miss_frac"))
    print("gpu util TWM/ctHO", mean(t, "gpu_util"), mean(by[("default", "ctHO")], "gpu_util"))
    print("gt500", {p: round(mean(by[("default", p)], "sit_gt500_frac", 100), 2) for p in order})
    print("ho in tool", mean(t, "ho_in_tool_frac"), "tasks moved", mean(t, "tasks_moved_frac"))
    print("interrupt/task ms", {p: round(mean(by[("default", p)], "interrupt_per_task_s", 1000), 1) for p in order})


def t_ablation():
    by = load("ablation")
    t = by[("default", "TWM")]
    rows = ["TWM", "TWM-noTool", "TWM-noDecode", "TWM-K1", "TWM-noC", "TWM-Point", "ctHO+Sync"]
    lab = dict(LABEL, **{"TWM": r"\textbf{TWM (full)}", "TWM-Point": r"$-$ conformal (Point)",
                         "ctHO+Sync": r"ctHO+Sync (no prediction)"})
    L = [r"% results_r2/ablation (10 seeds). Delta = paired difference to TWM, 95% CI.",
         r"\begin{table}[t]\centering",
         r"\caption{Component ablation (default setting, 10 seeds). Every variant keeps the deterministic tool-window sync. $\Delta$: paired increase of the mean SIT relative to full TWM (95\% CI).}\label{tab:ablation}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrr}\hline",
         r"Variant & SIT (ms) & $\Delta$ (ms) & P99 & Unint. & BH (GB)\\\hline"]
    for p in rows:
        d = by[("default", p)]
        dl = "--" if p == "TWM" else "$%+.1f\\pm%.1f$" % diff(d, t)
        L.append(f"{lab[p]} & {mean(d,'sit_mean',1000):.1f} & {dl} & {mean(d,'sit_p99',1000):.0f} & "
                 f"{mean(d,'moved_tasks_uninterrupted_frac',100):.1f}\\% & {mean(d,'net_GB'):.0f}\\\\" + (r"\hline" if p in ("TWM-Point",) else ""))
    L += [r"\hline\end{tabular}}", r"\end{table}", ""]
    write("tables_ablation.tex", "\n".join(L))


def t_toolpred():
    by = load("toolpred")
    L = [r"% results_r2/toolpred (10 seeds).",
         r"\begin{table}[t]\centering\caption{Effect of conformal calibration as the tool-duration predictor degrades (TWM vs.\ TWM-Point, 10 seeds, paired 95\% CI). \emph{type}: per-tool median only.}\label{tab:conformal}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrr}\hline",
         r"$\sigma$ & TWM (ms) & TWM-Point (ms) & Change & Backhaul change\\\hline"]
    for x in ["0.1", "0.35", "0.7", "1.0", "1.5", "type"]:
        t, p = by[(x, "TWM")], by[(x, "TWM-Point")]
        r = red(t, p)
        b = red(p, t, "net_GB")
        sig = "" if abs(r[0]) > r[1] else "$^{\\mathrm{n.s.}}$"
        L.append(f"{x if x!='type' else r'\emph{type}'} & {mean(t,'sit_mean',1000):.2f} & {mean(p,'sit_mean',1000):.2f} & "
                 f"$-{r[0]:.1f}\\%\\pm{r[1]:.1f}${sig} & ${-b[0]:+.1f}\\%$\\\\")
    L += [r"\hline\end{tabular}}\end{table}", ""]
    write("tables_conformal.tex", "\n".join(L))


if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    builders = sorted(k[2:] for k, v in list(globals().items()) if k.startswith("t_") and callable(v))
    for name in (builders if names == ["all"] else names):
        globals()["t_" + name]()


# ---------------------------------------------------------------- figures
COL = {"TWM": "#2a78d6", "ctHO+Sync": "#eb6834", "Pallas+Stream": "#1baf7a", "ctHO": "#eda100",
       "TWM-Point": "#e87ba4", "Pallas": "#6250d6", "Recompute": "#e34948", "ReactiveKV": "#008300",
       "Clairvoyant": "#6b6b6b", "TWM-noC": "#9085e9"}
MK = {"TWM": "o", "ctHO+Sync": "s", "Pallas+Stream": "^", "ctHO": "D", "TWM-Point": "v", "Pallas": "P",
      "Recompute": "X", "ReactiveKV": "<", "Clairvoyant": "", "TWM-noC": ">"}
NAME = {"TWM": "TWM", "ctHO+Sync": "ctHO+Sync", "Pallas+Stream": "Pallas+Stream", "ctHO": "ctHO", "TWM-Point": "TWM-Point",
        "Pallas": "Pallas", "Recompute": "Recompute", "ReactiveKV": "Reactive transfer", "Clairvoyant": "Oracle (ref.)",
        "TWM-noC": "TWM without compute awareness"}


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e4e0", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                         "legend.frameon": False, "lines.linewidth": 1.8, "lines.markersize": 5.5,
                         "pdf.fonttype": 42})
    return plt


def line(ax, xs, by, pol, key, scale=1.0, label=True):
    ys, es = [], []
    for x in xs:
        d = by[(x, pol)]
        v = col(d, key, scale)
        ys.append(S.fmean(v))
        es.append(ci(v))
    ls = "--" if pol == "Clairvoyant" else "-"
    xv = [float(x) for x in xs]
    ax.errorbar(xv, ys, yerr=es, color=COL[pol], marker=MK[pol] or None, ls=ls, capsize=2,
                label=NAME[pol] if label else None, lw=1.6 if pol != "Clairvoyant" else 1.2)
    return ys


def fig_pareto():
    plt = plt_setup()
    by = load("lambda")
    main = load("main")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for pol in ("TWM",):
        xs = sorted({x for x, p in by if p == pol}, key=float)
        bh = [mean(by[(x, pol)], "net_GB") for x in xs]
        sit = [mean(by[(x, pol)], "sit_mean", 1000) for x in xs]
        ax.plot(bh, sit, color=COL[pol], marker=MK[pol], label=NAME[pol])
        if pol == "TWM":
            for x, b, s in zip(xs, bh, sit):
                ax.annotate(f"$\\lambda$={float(x):g}", (b, s), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#555")
    for pol in ("TWM-Point", "ctHO+Sync", "Pallas+Stream", "Clairvoyant"):
        d = main[("default", pol)]
        ax.plot([mean(d, "net_GB")], [mean(d, "sit_mean", 1000)], color=COL[pol], marker=MK[pol] or "*", ls="none",
                markersize=7, label=NAME[pol])
    ax.set_xlabel("Backhaul traffic per run (GB)")
    ax.set_ylabel("Mean SIT (ms)")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 40]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figs", "r2_pareto.pdf"))
    print("fig pareto")


def t_bandwidth():
    by = load("bandwidth")
    xs = ["0.3", "1.0", "2.0", "4.5", "10.0"]
    order = ["TWM", "TWM-Point", "Pallas+Stream", "ctHO+Sync", "ctHO", "ReactiveKV", "Recompute", "Clairvoyant"]
    L = [r"% results_r2/bandwidth (10 seeds; the 4.5 Gbps column equals Table main).",
         r"\begin{table}[t]\centering\caption{Mean / 99th-percentile SIT (ms) versus backhaul bandwidth per link (10 seeds). --: unstable (queues never drain).}\label{tab:bw}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrr}\hline",
         r"Method & 0.3\,Gbps & 1\,Gbps & 2\,Gbps & 4.5\,Gbps & 10\,Gbps\\\hline"]
    for p in order:
        cells = []
        for x in xs:
            d = by[(x, p)]
            cells.append("--" if unstable(d) else f"{mean(d,'sit_mean',1000):.1f} / {mean(d,'sit_p99',1000):.0f}")
        L.append(NAME[p].replace("Oracle (ref.)", "Oracle (reference)") + " & " + " & ".join(cells) + r"\\")
    L += [r"\hline\end{tabular}}\end{table}", ""]
    write("tables_bw.tex", "\n".join(L))
    for b in ("ctHO+Sync", "Pallas+Stream", "ctHO"):
        rr = [red(by[(x, "TWM")], by[(x, b)]) for x in xs]
        rq = [red(by[(x, "TWM")], by[(x, b)], "sit_p99") for x in xs]
        print("bw TWM vs", b, "mean", [round(v[0], 1) for v in rr], "p99", [round(v[0], 1) for v in rq])
    print("TWM vs Point", [round(red(by[(x, 'TWM')], by[(x, 'TWM-Point')])[0], 1) for x in xs])
    print("unstable", [(x, p) for x in xs for p in order if unstable(by[(x, p)])])
    print("BH ratio TWM/sync", [round(mean(by[(x, 'TWM')], 'net_GB') / mean(by[(x, 'ctHO+Sync')], 'net_GB'), 2) for x in xs])
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for p in ["Recompute", "ctHO", "ctHO+Sync", "Pallas+Stream", "TWM-Point", "TWM", "Clairvoyant"]:
        line(ax, xs, by, p, "sit_p99", 1000)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.3, 1, 2, 4.5, 10])
    ax.set_xticklabels(["0.3", "1", "2", "4.5", "10"])
    ax.set_xlabel("Backhaul bandwidth per link (Gbps)")
    ax.set_ylabel("99th-percentile SIT (ms)")
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.set_size_inches(3.5, 3.1)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figs", "r2_bandwidth.pdf"), bbox_inches="tight")


def fig_lines(exp, key, ylab, xlab, fname, pols, scale=1000.0, logy=True, xs=None, ax=None, legend=True):
    plt = plt_setup()
    by = load(exp)
    xs = xs or sorted({x for x, p in by}, key=float)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for p in pols:
        line(ax, xs, by, p, key, scale)
    if logy:
        ax.set_yscale("log")
        from matplotlib.ticker import ScalarFormatter, NullFormatter
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    if legend:
        ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    if own:
        fig.set_size_inches(3.5, 3.0)
        fig.tight_layout()
        fig.savefig(os.path.join(PAPER, "figs", fname), bbox_inches="tight")
    return ax


def stats_speed():
    by = load("speed")
    for x in ["8.0", "13.9", "20.0", "28.0"]:
        print(x, {p: round(mean(by[(x, p)], "sit_mean", 1000), 1) for p in BASE6},
              "vs sync", round(red(by[(x, "TWM")], by[(x, "ctHO+Sync")])[0], 1),
              "vs P+S", round(red(by[(x, "TWM")], by[(x, "Pallas+Stream")])[0], 1))


BASE6 = ["ctHO", "ctHO+Sync", "Pallas+Stream", "TWM", "TWM-Point", "Clairvoyant"]


def t_detour():
    by = load("detour")
    L = [r"% results_r2/detour (5 seeds).",
         r"\begin{table}[t]\centering\caption{Anchoring with a hop budget $h$ (5 seeds): migrated resumes per run, handover-induced interruption per task (ms), added path latency per step (ms) and GPU load imbalance (max/mean over nodes).}\label{tab:detour}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrrr}\hline",
         r"$h$ & Migrations & ctHO & ctHO+Sync & TWM & Path (ms) & Imbal.\\\hline"]
    for x, lab in (("0", "0 (hard HO)"), ("1", "1"), ("2", "2"), ("99", r"$\infty$")):
        g = lambda p, k, s=1.0: mean(by[(x, p)], k, s)  # noqa: E731
        L.append(f"{lab} & {g('TWM','moved_resumes'):.0f} & {g('ctHO','interrupt_per_task_s',1000):.1f} & "
                 f"{g('ctHO+Sync','interrupt_per_task_s',1000):.1f} & {g('TWM','interrupt_per_task_s',1000):.1f} & "
                 f"{g('TWM','path_delay_ms_per_step'):.2f} & {g('TWM','gpu_util_max')/g('TWM','gpu_util'):.2f}\\\\")
    L += [r"\hline\end{tabular}}\end{table}", ""]
    write("tables_detour.tex", "\n".join(L))


def fig_memory():
    plt = plt_setup()
    by = load("memory")
    xs = ["5.0", "8.0", "18.0"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    pols = ["ctHO", "ctHO+Sync", "Pallas+Stream", "TWM-Point", "TWM", "Clairvoyant"]
    for p in pols:
        line(axs[0], xs, by, p, "sit_state_mean", 1000)
    axs[0].set_yscale("log")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    axs[0].yaxis.set_major_formatter(ScalarFormatter())
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xlabel("GPU memory for KV cache per node (GB)")
    axs[0].set_xticks([5, 8, 18])
    axs[0].set_ylabel("Wait for KV state (ms)")
    # admission wait at 5 GB: grouped bars (the only memory-bound point)
    bp = pols + ["TWM-noC"]
    vals = [mean(by[("5.0", p)], "sit_mem_mean", 1000) for p in bp]
    errs = [ci(col(by[("5.0", p)], "sit_mem_mean", 1000)) for p in bp]
    axs[1].barh(range(len(bp)), vals, xerr=errs, color=[COL[p] for p in bp], height=0.65, capsize=2)
    axs[1].set_yticks(range(len(bp)))
    axs[1].set_yticklabels([NAME[p] for p in bp], fontsize=7)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("Wait for GPU admission at 5 GB (ms)")
    axs[1].grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        axs[1].text(v + errs[i] + 12, i, f"{v:.0f}", va="center", fontsize=7, color="#333")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=6, loc="lower center", bbox_to_anchor=(0.3, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(PAPER, "figs", "r2_memory.pdf"), bbox_inches="tight")


def fig_speed():
    fig_lines("speed", "sit_mean", "Mean SIT (ms)", "Mean vehicle speed (m/s)", "r2_speed.pdf",
              ["ctHO", "ctHO+Sync", "Pallas+Stream", "TWM-Point", "TWM", "Clairvoyant"])


def t_trace():
    by = load("trace")
    xs = ["s42", "s43", "s44"]
    pols = ["TWM", "TWM-Point", "Pallas+Stream", "ctHO+Sync", "Pallas", "ctHO", "Recompute", "Clairvoyant"]

    def pooled(p, k, scale=1.0):
        v = [float(by[(x, p)][s][k]) * scale for x in xs for s in sorted(by[(x, p)])]
        return S.fmean(v), ci(v)

    def pooled_red(a, b, k="sit_mean"):
        v = [100 * (1 - float(by[(x, a)][s][k]) / float(by[(x, b)][s][k])) for x in xs for s in sorted(by[(x, a)])]
        return S.fmean(v), ci(v)
    L = [r"% results_r2/trace: MoST Monaco network, SUMO, 3 independent demand realisations x 4 seeds.",
         r"\begin{table}[t]\centering",
         r"\caption{SUMO traffic on a real road network (MoST Monaco~\cite{most}, 7$\times$7 cells of 300\,m, 4.5\,Gbps): 3 independent SUMO demand realisations $\times$ 4 seeds. SIT in ms (mean $\pm$ 95\% CI over the 12 runs).}\label{tab:trace}",
         r"\resizebox{\columnwidth}{!}{\begin{tabular}{lrrrrr}\hline",
         r"Method & Mean SIT & P99 & SIT$>$100\,ms (\%) & Unint.\ (\%) & BH (GB)\\\hline"]
    for p in pols:
        m, c = pooled(p, "sit_mean", 1000)
        L.append(f"{NAME[p].replace('Oracle (ref.)','Oracle (reference)')} & {m:.1f} $\\pm$ {c:.1f} & {pooled(p,'sit_p99',1000)[0]:.0f} & "
                 f"{pooled(p,'sit_gt100_frac',100)[0]:.1f} & {pooled(p,'moved_tasks_uninterrupted_frac',100)[0]:.1f} & {pooled(p,'net_GB')[0]:.0f}\\\\"
                 + (r"\hline" if p in ("TWM-Point",) else ""))
    L += [r"\hline\end{tabular}}", r"\end{table}", ""]
    write("tables_trace.tex", "\n".join(L))
    for b in ("ctHO+Sync", "Pallas+Stream", "ctHO", "Pallas", "TWM-Point"):
        print("trace TWM vs", b, [round(v, 1) for v in pooled_red("TWM", b)], "p99", [round(v, 1) for v in pooled_red("TWM", b, "sit_p99")],
              "per-realisation", [round(red(by[(x, 'TWM')], by[(x, b)])[0], 1) for x in xs])
    print("oracle gap", [round(v, 2) for v in (pooled("TWM", "sit_mean", 1000)[0] - pooled("Clairvoyant", "sit_mean", 1000)[0],)])
    print("BH TWM / sync", pooled("TWM", "net_GB")[0] / pooled("ctHO+Sync", "net_GB")[0])
    print("epoch coverage", pooled("TWM", "ep_cov_dest"), pooled("TWM", "ep_cov_time"), "prune miss", pooled("TWM", "ep_pruned_miss_frac"))


def t_gpubound():
    by = load("gpubound")
    x = "laptop"
    pols = ["TWM", "TWM-noC", "TWM-Point", "Pallas+Stream", "ctHO+Sync", "Pallas", "ctHO", "Clairvoyant"]
    for p in pols:
        d = by[(x, p)]
        print(f"{p:14s} SIT {mean(d,'sit_mean',1000):8.1f}±{ci(col(d,'sit_mean',1000)):6.1f} P99 {mean(d,'sit_p99',1000):7.0f} "
              f"JCT {mean(d,'jct_mean'):6.1f} BH {mean(d,'net_GB'):6.0f} gpu {mean(d,'gpu_util'):.2f}")
    t = by[(x, "TWM")]
    for b in pols[1:]:
        print(" TWM vs", b, [round(v, 1) for v in red(t, by[(x, b)])], "p99", [round(v, 1) for v in red(t, by[(x, b)], "sit_p99")],
              "jct", [round(v, 2) for v in diff(t, by[(x, b)], "jct_mean", 1.0)])


def fig_load():
    plt = plt_setup()
    by = load("loadsat")
    xs = ["4", "12", "18", "24"]
    pols = ["ctHO", "ctHO+Sync", "Pallas+Stream", "TWM-Point", "TWM", "Clairvoyant"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for p in pols:
        line(axs[0], xs, by, p, "sit_mean", 1000)
        line(axs[1], xs, by, p, "jct_mean", 1.0, label=False)
    axs[0].set_yscale("log")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    axs[0].yaxis.set_major_formatter(ScalarFormatter())
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    for ax in axs:
        ax.set_xlabel("Agents per fog node")
        ax.set_xticks([4, 12, 18, 24])
    axs[0].set_ylabel("Mean SIT (ms)")
    axs[1].set_ylabel("Mean task completion time (s)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(PAPER, "figs", "r2_load.pdf"), bbox_inches="tight")


def stats_load():
    by = load("loadsat")
    for x in ["4", "12", "18", "24"]:
        print(x, "gpu", round(mean(by[(x, "ctHO")], "gpu_util"), 2), "TWM", round(mean(by[(x, "TWM")], "gpu_util"), 2),
              {p: (round(mean(by[(x, p)], "sit_mean", 1000), 1), round(mean(by[(x, p)], "jct_mean"), 1),
                   round(mean(by[(x, p)], "sit_mem_mean", 1000), 0)) for p in BASE6},
              "unstable", [p for p in BASE6 if unstable(by[(x, p)])])
        t = by[(x, "TWM")]
        for b in ("ctHO+Sync", "Pallas+Stream", "TWM-Point", "Clairvoyant", "ctHO"):
            print("   vs", b, [round(v, 1) for v in red(t, by[(x, b)])], "jct s", [round(v, 2) for v in diff(t, by[(x, b)], "jct_mean", 1.0)])
