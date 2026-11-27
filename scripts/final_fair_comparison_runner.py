#!/usr/bin/env python3
"""
Final fair NSGA-II vs MOGWO comparison for MM-RCPSMOP-LSS.

Design
------
- Common objective-function evaluation budget: 15,000 NFE per run.
- 20 paired random seeds per instance.
- Tuned NSGA-II: pop=150, pc=0.90, pm=0.30, independent mode mutation=0.30.
- Tuned MOGWO: pack=150, archive=50.
- Baseline economic parameters: IC=2, OC=100, CI=20.
- Run-level Pareto fronts are saved before any metric is calculated.
- Per-instance common normalization bounds are computed from ALL fronts of
  BOTH algorithms and ALL paired runs.
- Primary metric: normalized 2-D hypervolume (HV), reference (1.1, 1.1).
- Secondary metrics: MID, DM, QM, NPS and runtime.
- NPS is descriptive only.
- QM is computed within each paired seed by pooling the two algorithms' fronts.
"""

from __future__ import annotations
import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import Mm_rcpsmop_nsga2_fairhv as ns
import Mm_rcpsmop_mogwo_fairhv as mg
from mm_rcpsmop_metrics_fair import (
    pooled_bounds, compute_hv_2d, compute_mid, compute_dm,
    nondominated_2d
)

try:
    from scipy.stats import wilcoxon, rankdata
except Exception:
    wilcoxon = None
    rankdata = None


NFE_MAX = 15000
SEEDS = list(range(1, 21))
REF_POINT = (1.1, 1.1)

NSGA_PARAMS = dict(
    pop_size=150,
    max_evals=NFE_MAX,
    p_cross=0.90,
    p_mut=0.30,
    p_mut_decay=0.99,
    p_mode=0.30,
)

MOGWO_PARAMS = dict(
    n_wolves=150,
    max_evals=NFE_MAX,
    archive_size=50,
)

BASE_IC = 2.0
BASE_OC = 100.0
BASE_CI = 20.0


def read_manifest(path: Path, allprobs: Path):
    rows = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            label = r["label"].strip()
            f = r["file"].strip()
            if not f:
                raise ValueError(f"Missing file for instance label '{label}' in manifest.")
            p = Path(f)
            if not p.is_absolute():
                p = allprobs / p
            if not p.exists():
                raise FileNotFoundError(f"{label}: instance file not found: {p}")
            rows.append((label, p.resolve()))
    if not rows:
        raise ValueError("Manifest contains no instances.")
    return rows


def parse_instance(parser, path: Path):
    tmp = parser(str(path), CI=BASE_CI)
    K = tmp.K
    return parser(
        str(path), CI=BASE_CI,
        OC_mat={k: BASE_OC for k in range(1, K + 1)},
        IC_mat={k: BASE_IC for k in range(1, K + 1)},
    )


def pointset(front):
    return sorted({(float(c.F1), float(c.F2)) for c in front})


def append_csv(path: Path, fieldnames, row):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)
        fh.flush()


def load_completed(runs_csv: Path):
    done = set()
    if not runs_csv.exists():
        return done
    with runs_csv.open(newline="") as fh:
        for r in csv.DictReader(fh):
            done.add((r["instance"], r["algorithm"], int(r["seed"])))
    return done


def execute(instances, outdir: Path):
    runs_csv = outdir / "runs_raw.csv"
    fronts_csv = outdir / "fronts_raw.csv"

    run_fields = [
        "instance", "file", "algorithm", "seed", "max_evals", "actual_nfe",
        "runtime_s", "front_size"
    ]
    front_fields = ["instance", "algorithm", "seed", "point", "F1", "F2"]

    completed = load_completed(runs_csv)
    total = len(instances) * 2 * len(SEEDS)
    counter = 0

    for label, fpath in instances:
        for seed in SEEDS:
            for algorithm in ("NSGAII", "MOGWO"):
                counter += 1
                key = (label, algorithm, seed)
                if key in completed:
                    print(f"[{counter}/{total}] SKIP {label} {algorithm} seed={seed}")
                    continue

                print(f"[{counter}/{total}] {label} {algorithm} seed={seed}", flush=True)
                if algorithm == "NSGAII":
                    inst = parse_instance(ns.parse_mm_file, fpath)
                    params = ns.NSGAIIParams(seed=seed, **NSGA_PARAMS)
                    t0 = time.perf_counter()
                    front, history = ns.run_nsga2(inst, params, verbose=False)
                    runtime = time.perf_counter() - t0
                    actual_nfe = history[-1]["nfe"] if history else params.pop_size
                else:
                    inst = parse_instance(mg.parse_mm_file, fpath)
                    params = mg.MOGWOParams(seed=seed, **MOGWO_PARAMS)
                    t0 = time.perf_counter()
                    front, history = mg.run_mogwo(inst, params, verbose=False)
                    runtime = time.perf_counter() - t0
                    actual_nfe = history[-1]["nfe"] if history else params.n_wolves

                pts = pointset(front)
                if actual_nfe != NFE_MAX:
                    raise RuntimeError(
                        f"{label} {algorithm} seed={seed}: NFE={actual_nfe}, expected {NFE_MAX}"
                    )
                if not pts:
                    raise RuntimeError(f"{label} {algorithm} seed={seed}: empty feasible front")

                append_csv(runs_csv, run_fields, {
                    "instance": label,
                    "file": str(fpath),
                    "algorithm": algorithm,
                    "seed": seed,
                    "max_evals": NFE_MAX,
                    "actual_nfe": actual_nfe,
                    "runtime_s": runtime,
                    "front_size": len(pts),
                })
                for j, (f1, f2) in enumerate(pts, 1):
                    append_csv(fronts_csv, front_fields, {
                        "instance": label,
                        "algorithm": algorithm,
                        "seed": seed,
                        "point": j,
                        "F1": f1,
                        "F2": f2,
                    })


def qm_for_pair(front_a, front_b):
    """Purity-style QM: fraction of each algorithm front surviving pooled ND filtering."""
    A = set(front_a)
    B = set(front_b)
    global_nd = set(nondominated_2d(list(A | B)))
    qa = len(A & global_nd) / len(A) if A else float("nan")
    qb = len(B & global_nd) / len(B) if B else float("nan")
    return qa, qb


def rank_biserial_paired(x, y):
    """Positive value means x tends to exceed y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0 or rankdata is None:
        return 0.0
    ranks = rankdata(np.abs(d))
    pos = ranks[d > 0].sum()
    neg = ranks[d < 0].sum()
    den = pos + neg
    return float((pos - neg) / den) if den else 0.0


def holm_adjust(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def analyze(outdir: Path):
    runs = pd.read_csv(outdir / "runs_raw.csv")
    fronts = pd.read_csv(outdir / "fronts_raw.csv")

    # Group run fronts.
    front_map: Dict[Tuple[str, str, int], List[Tuple[float, float]]] = defaultdict(list)
    for r in fronts.itertuples(index=False):
        front_map[(r.instance, r.algorithm, int(r.seed))].append((float(r.F1), float(r.F2)))

    metric_rows = []
    bounds_rows = []

    for inst in sorted(runs["instance"].unique()):
        all_fronts = [
            front_map[(inst, alg, seed)]
            for alg in ("NSGAII", "MOGWO")
            for seed in SEEDS
        ]
        b = pooled_bounds(all_fronts)
        bounds_rows.append({
            "instance": inst,
            "f1_min": b.f1_min, "f1_max": b.f1_max,
            "f2_min": b.f2_min, "f2_max": b.f2_max,
            "hv_ref_f1": REF_POINT[0], "hv_ref_f2": REF_POINT[1],
        })

        # Pair-specific QM.
        qm = {}
        for seed in SEEDS:
            qa, qb = qm_for_pair(
                front_map[(inst, "NSGAII", seed)],
                front_map[(inst, "MOGWO", seed)]
            )
            qm[("NSGAII", seed)] = qa
            qm[("MOGWO", seed)] = qb

        for alg in ("NSGAII", "MOGWO"):
            for seed in SEEDS:
                fr = front_map[(inst, alg, seed)]
                rr = runs[
                    (runs.instance == inst) &
                    (runs.algorithm == alg) &
                    (runs.seed == seed)
                ].iloc[0]
                metric_rows.append({
                    "instance": inst,
                    "algorithm": alg,
                    "seed": seed,
                    "HV": compute_hv_2d(fr, b, REF_POINT),
                    "MID": compute_mid(fr, b),
                    "DM": compute_dm(fr, b),
                    "QM": qm[(alg, seed)],
                    "NPS": len(set(fr)),
                    "runtime_s": float(rr.runtime_s),
                })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(outdir / "metrics_run_level.csv", index=False)
    pd.DataFrame(bounds_rows).to_csv(outdir / "normalization_bounds.csv", index=False)

    # Descriptive per instance/algorithm.
    desc_rows = []
    for (inst, alg), g in metrics.groupby(["instance", "algorithm"], sort=False):
        for metric in ["HV", "MID", "DM", "QM", "NPS", "runtime_s"]:
            vals = g[metric].dropna().astype(float).values
            n = len(vals)
            mean = float(np.mean(vals)) if n else float("nan")
            sd = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
            med = float(np.median(vals)) if n else float("nan")
            q1 = float(np.quantile(vals, .25)) if n else float("nan")
            q3 = float(np.quantile(vals, .75)) if n else float("nan")
            ci = 1.96 * sd / math.sqrt(n) if n > 1 else float("nan")
            desc_rows.append({
                "instance": inst, "algorithm": alg, "metric": metric,
                "n": n, "mean": mean, "sd": sd, "median": med,
                "q1": q1, "q3": q3,
                "ci95_low": mean - ci if n > 1 else float("nan"),
                "ci95_high": mean + ci if n > 1 else float("nan"),
            })
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(outdir / "instance_descriptive_statistics.csv", index=False)

    # Run-level paired tests for each instance.
    test_rows = []
    tested_metrics = ["HV", "MID", "DM", "QM", "runtime_s"]
    for inst in sorted(metrics.instance.unique()):
        for metric in tested_metrics:
            a = metrics[(metrics.instance == inst) & (metrics.algorithm == "NSGAII")].sort_values("seed")
            b = metrics[(metrics.instance == inst) & (metrics.algorithm == "MOGWO")].sort_values("seed")
            x = a[metric].astype(float).values
            y = b[metric].astype(float).values
            mask = np.isfinite(x) & np.isfinite(y)
            x, y = x[mask], y[mask]
            if len(x) == 0:
                p = float("nan")
            elif np.allclose(x, y):
                p = 1.0
            elif wilcoxon is not None:
                p = float(wilcoxon(x, y, alternative="two-sided",
                                   zero_method="wilcox", method="auto").pvalue)
            else:
                p = float("nan")
            test_rows.append({
                "instance": inst,
                "metric": metric,
                "n_pairs": len(x),
                "median_NSGAII": float(np.median(x)) if len(x) else float("nan"),
                "median_MOGWO": float(np.median(y)) if len(y) else float("nan"),
                "median_diff_NSGA_minus_MOGWO":
                    float(np.median(x-y)) if len(x) else float("nan"),
                "rank_biserial_NSGA_minus_MOGWO":
                    rank_biserial_paired(x, y) if len(x) else float("nan"),
                "p_raw": p,
            })

    tests = pd.DataFrame(test_rows)
    # Holm adjustment across the 19 instance tests within each metric.
    tests["p_holm"] = np.nan
    for metric, idx in tests.groupby("metric").groups.items():
        ids = list(idx)
        vals = tests.loc[ids, "p_raw"].values
        finite = np.isfinite(vals)
        if finite.any():
            adjusted = np.full(len(vals), np.nan)
            adjusted[finite] = holm_adjust(vals[finite])
            tests.loc[ids, "p_holm"] = adjusted
    tests.to_csv(outdir / "paired_wilcoxon_by_instance.csv", index=False)

    # Overall paired test on 19 instance-level means; NPS excluded.
    wide = desc[desc.metric.isin(tested_metrics)].pivot_table(
        index=["instance", "metric"], columns="algorithm", values="mean"
    ).reset_index()
    overall_rows = []
    for metric in tested_metrics:
        z = wide[wide.metric == metric].dropna(subset=["NSGAII", "MOGWO"])
        x, y = z["NSGAII"].values, z["MOGWO"].values
        if len(x) == 0:
            p = float("nan")
        elif np.allclose(x, y):
            p = 1.0
        elif wilcoxon is not None:
            p = float(wilcoxon(x, y, alternative="two-sided",
                               zero_method="wilcox", method="auto").pvalue)
        else:
            p = float("nan")
        overall_rows.append({
            "metric": metric,
            "instances": len(x),
            "median_instance_mean_NSGAII": float(np.median(x)),
            "median_instance_mean_MOGWO": float(np.median(y)),
            "rank_biserial_NSGA_minus_MOGWO": rank_biserial_paired(x, y),
            "p_raw": p,
        })
    overall = pd.DataFrame(overall_rows)
    finite = np.isfinite(overall["p_raw"].values)
    overall["p_holm"] = np.nan
    if finite.any():
        overall.loc[finite, "p_holm"] = holm_adjust(overall.loc[finite, "p_raw"].values)
    overall.to_csv(outdir / "overall_paired_wilcoxon_instance_means.csv", index=False)

    print("\nAnalysis complete.")
    print("Primary output:", outdir / "metrics_run_level.csv")
    print("Instance summaries:", outdir / "instance_descriptive_statistics.csv")
    print("Run-level paired tests:", outdir / "paired_wilcoxon_by_instance.csv")
    print("Overall tests:", outdir / "overall_paired_wilcoxon_instance_means.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="final_comparison_instances.csv")
    ap.add_argument("--allprobs", default="Allprobs")
    ap.add_argument("--outdir", default="final_fair_comparison_results")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        instances = read_manifest(Path(args.manifest), Path(args.allprobs))
        execute(instances, outdir)

    analyze(outdir)


if __name__ == "__main__":
    main()
