"""Paired (same-seed) comparison against a reference policy + Markdown report.

Because every policy sees identical mobility and workload for a given seed
(common random numbers), differences should be tested *paired by seed*;
this removes most between-seed variance.

Usage: python analyze.py [results_dir] [--ref ctHO]
Writes results/<exp>/paired.csv and results/REPORT.md
"""
import argparse
import csv
import math
import os
import statistics as S

from run_experiments import t95

KEYS = [("sit_mean", 1000, "Mean SIT (ms)"), ("sit_p95", 1000, "P95 SIT (ms)"),
        ("sit_zero_frac", 100, "Zero-stall migrated resumes (%)"), ("jct_mean", 1, "Mean JCT (s)"),
        ("net_GB", 1, "Backhaul (GB)"), ("wasted_GB", 1, "Wasted (GB)"),
        ("replica_prefill_Mtok", 1, "Replica prefill (M tok)"),
        ("sit_state_mean", 1000, "State wait (ms)"), ("interrupt_per_task_s", 1000, "Interruption/task (ms)"),
        ("moved_tasks_uninterrupted_frac", 100, "Moved tasks uninterrupted (%)")]


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def paired(rows, ref, metric):
    by = {}
    for r in rows:
        by.setdefault((r["x"], r["seed"]), {})[r["policy"]] = r
    out = {}
    for (x, seed), d in by.items():
        if ref not in d:
            continue
        for p, r in d.items():
            a, b = r[metric], d[ref][metric]
            if isinstance(a, float) and isinstance(b, float) and not (math.isnan(a) or math.isnan(b)):
                out.setdefault((x, p), []).append(a - b)
    res = []
    for (x, p), v in out.items():
        mu = S.fmean(v)
        ci = t95(len(v)) * S.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else math.nan
        res.append({"x": x, "policy": p, "metric": metric, "mean_diff_vs_ref": mu, "ci95": ci,
                    "significant": (abs(mu) > ci) if not math.isnan(ci) else False, "n": len(v)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results")
    ap.add_argument("--ref", default="ctHO")
    a = ap.parse_args()
    main_with(a.results, a.ref)


def main_with(results="results", ref="ctHO"):
    class A:
        pass
    a = A()
    a.results, a.ref = results, ref
    lines = ["# Simulation report", "", f"Paired comparisons are against **{a.ref}** (same seed).", ""]
    for exp in sorted(os.listdir(a.results)):
        raw = os.path.join(a.results, exp, "raw.csv")
        summ = os.path.join(a.results, exp, "summary.csv")
        if not os.path.exists(raw):
            continue
        rows = load(raw)
        if not any(r["policy"] == a.ref for r in rows):
            continue
        pr = []
        for m, _, _ in KEYS:
            pr += paired(rows, a.ref, m)
        if pr:
            with open(os.path.join(a.results, exp, "paired.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(pr[0].keys()))
                w.writeheader()
                w.writerows(pr)
        sm = load(summ)
        lines += [f"## {exp}", ""]
        xs = sorted({r["x"] for r in sm}, key=lambda v: (isinstance(v, str), v))
        for x in xs:
            lines += [f"**x = {x}**", "", "| policy | " + " | ".join(k[2] for k in KEYS) + " |",
                      "|---" * (len(KEYS) + 1) + "|"]
            for r in sorted([r for r in sm if r["x"] == x], key=lambda r: r["sit_mean"]):
                cells = []
                for m, sc, _ in KEYS:
                    v, ci = r[m], r.get(m + "_ci", math.nan)
                    cells.append(f"{v * sc:.3g} ± {ci * sc:.2g}" if isinstance(v, float) else str(v))
                lines.append(f"| {r['policy']} | " + " | ".join(cells) + " |")
            lines.append("")
    with open(os.path.join(a.results, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", os.path.join(a.results, "REPORT.md"))


if __name__ == "__main__":
    main()
