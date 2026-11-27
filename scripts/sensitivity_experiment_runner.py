#!/usr/bin/env python3
"""
MM-RCPSMOP-LSS sensitivity experiments
=======================================

Runs the sensitivity analysis with the tuned NSGA-II under a fixed
NFE_max = 15,000 objective-function evaluations per stochastic run.

Stages
------
1) structural : 2^3 factorial over RFN, RFR, RSR; RSN fixed at 1.0.
                Three benchmark instances per structural combination.
2) economic   : 3-factor Box-Behnken design for IC, OC, CI on j3010_2.mm.
                Standard 15-run design (12 edge points + 3 center runs).
3) storage    : storage multiplier lambda in {1.00,1.25,1.50,2.00}
                on j3056_1.mm, j3056_3.mm, j3056_5.mm.

Outputs are checkpointed after EVERY run, so the script can be stopped and
restarted without losing completed work.
"""

from __future__ import annotations
import argparse
import csv
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import Mm_rcpsmop_nsga2_fairhv as ns


# ---------------------------------------------------------------------------
# Fixed algorithm and baseline model settings
# ---------------------------------------------------------------------------
NFE_MAX = 15000
POP_SIZE = 150
P_CROSS = 0.90
P_MUT = 0.30
P_MUT_DECAY = 0.99
P_MODE = 0.30

BASE_IC = 2.0
BASE_OC = 100.0
BASE_CI = 20.0
BASE_STORAGE_MULT = 1.00

DEFAULT_SEEDS = list(range(1, 21))

# Correct PSPLIB J30 structural groups:
# (scenario, RFN, RSN, RFR, RSR, files)
STRUCTURAL_GROUPS = [
    ("S01", 0.50, 1.00, 0.50, 0.50, ["j3019_2.mm",  "j3019_5.mm",  "j3019_8.mm"]),
    ("S02", 0.50, 1.00, 0.50, 1.00, ["j3024_3.mm",  "j3024_4.mm",  "j3024_7.mm"]),
    ("S03", 0.50, 1.00, 1.00, 0.50, ["j3025_10.mm", "j3025_2.mm",  "j3025_6.mm"]),
    ("S04", 0.50, 1.00, 1.00, 1.00, ["j3030_1.mm",  "j3030_10.mm", "j3030_3.mm"]),
    ("S05", 1.00, 1.00, 0.50, 0.50, ["j3049_10.mm", "j3049_6.mm",  "j3049_7.mm"]),
    ("S06", 1.00, 1.00, 0.50, 1.00, ["j3056_1.mm",  "j3056_3.mm",  "j3056_5.mm"]),
    ("S07", 1.00, 1.00, 1.00, 0.50, ["j3058_10.mm", "j3058_3.mm",  "j3058_5.mm"]),
    ("S08", 1.00, 1.00, 1.00, 1.00, ["j3064_4.mm",  "j3064_7.mm",  "j3064_10.mm"]),
]

# Standard three-factor Box-Behnken design, coded -1,0,+1:
# IC: -1=1, 0=3, +1=5
# OC: -1=50, 0=100, +1=150
# CI: -1=0, 0=20, +1=40
# Three center rows are retained as independent design replicates.
BBD_CODED = [
    (-1,-1, 0), (-1, 1, 0), ( 1,-1, 0), ( 1, 1, 0),
    (-1, 0,-1), (-1, 0, 1), ( 1, 0,-1), ( 1, 0, 1),
    ( 0,-1,-1), ( 0,-1, 1), ( 0, 1,-1), ( 0, 1, 1),
    ( 0, 0, 0), ( 0, 0, 0), ( 0, 0, 0),
]
IC_MAP = {-1: 1.0, 0: 3.0, 1: 5.0}
OC_MAP = {-1: 50.0, 0: 100.0, 1: 150.0}
CI_MAP = {-1: 0.0, 0: 20.0, 1: 40.0}

ECONOMIC_INSTANCE = "j3010_2.mm"

STORAGE_INSTANCES = ["j3056_1.mm", "j3056_3.mm", "j3056_5.mm"]
STORAGE_LEVELS = [1.00, 1.25, 1.50, 2.00]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def append_csv(path: Path, fieldnames: List[str], row: Dict):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)
        fh.flush()


def parse_seed_spec(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def infer_rep(fname: str) -> int:
    stem = Path(fname).stem
    try:
        return int(stem.rsplit("_", 1)[1])
    except Exception:
        return -1


def parse_instance(path: Path, IC: float, OC: float, CI: float):
    tmp = ns.parse_mm_file(str(path), CI=CI)
    K = tmp.K
    inst = ns.parse_mm_file(
        str(path),
        CI=CI,
        OC_mat={k: float(OC) for k in range(1, K + 1)},
        IC_mat={k: float(IC) for k in range(1, K + 1)},
    )
    return inst


def set_storage_multiplier(inst, lam: float):
    for k in range(1, inst.K + 1):
        qmax = max(
            (inst.req_NR.get((i, k, m), 0)
             for i in inst.modes for m in inst.modes[i]),
            default=0
        )
        inst.S[k] = math.ceil(float(lam) * float(qmax))


def storage_capacities_string(inst) -> str:
    return ";".join(f"{k}:{inst.S[k]:g}" for k in range(1, inst.K + 1))


def selected_modes_fast_share(inst, decoded: Dict) -> float:
    mode = decoded["mode"]
    real = []
    for i in range(1, inst.N + 1):
        # exclude zero-duration dummy source/sink
        if all(inst.d.get((i, m), 0) == 0 for m in inst.modes.get(i, [])):
            continue
        real.append(i)
    if not real:
        return float("nan")
    fastest = 0
    for i in real:
        chosen = mode[i]
        dmin = min(inst.d[i, m] for m in inst.modes[i])
        if inst.d[i, chosen] == dmin:
            fastest += 1
    return fastest / len(real)


def solution_operational_metrics(inst, chrom) -> Dict[str, float]:
    d = chrom._decoded or ns.decode(chrom, inst)
    if not d.get("feasible", False):
        raise RuntimeError("Final Pareto set unexpectedly contains an infeasible solution.")

    mode = d["mode"]
    order_time = d["order_time"]
    inventory = d["inventory"]

    # Unique order event = one material k received at one time t.
    order_events = set()
    for i in range(1, inst.N + 1):
        m = mode.get(i)
        if m is None:
            continue
        for k in range(1, inst.K + 1):
            qty = float(inst.r.get((i, k, m), 0.0))
            if qty > 0:
                order_events.add((k, int(order_time[i, k])))

    inv_sum = 0.0
    max_util = 0.0
    util_sum = 0.0
    util_n = 0
    for k in range(1, inst.K + 1):
        cap = float(inst.S[k])
        for t in range(0, inst.T + 1):
            val = float(inventory.get((k, t), 0.0))
            inv_sum += val
            if cap > 0:
                util = val / cap
                max_util = max(max_util, util)
                util_sum += util
                util_n += 1

    avg_total_inventory = inv_sum / (inst.T + 1)
    mean_inventory_per_material = inv_sum / max(inst.K * (inst.T + 1), 1)
    mean_storage_utilization = util_sum / util_n if util_n else float("nan")

    inv_cost = sum(
        float(inventory.get((k, t), 0.0)) * float(inst.IC[k])
        for k in range(1, inst.K + 1)
        for t in range(0, inst.T + 1)
    )
    ordering_cost = sum(float(inst.OC[k]) for (k, _t) in order_events)
    indirect_cost = float(chrom.F1) * float(inst.CI)

    return {
        "F1": float(chrom.F1),
        "F2": float(chrom.F2),
        "order_count": float(len(order_events)),
        "avg_total_inventory": float(avg_total_inventory),
        "mean_inventory_per_material": float(mean_inventory_per_material),
        "max_storage_utilization": float(max_util),
        "mean_storage_utilization": float(mean_storage_utilization),
        "fastest_mode_share": float(selected_modes_fast_share(inst, d)),
        "inventory_cost": float(inv_cost),
        "ordering_cost": float(ordering_cost),
        "indirect_cost": float(indirect_cost),
    }


def summarize_front(inst, front) -> Tuple[Dict, List[Dict]]:
    solrows = [solution_operational_metrics(inst, c) for c in front]
    if not solrows:
        raise RuntimeError("Empty feasible Pareto front.")

    keys = [
        "F1", "F2", "order_count", "avg_total_inventory",
        "mean_inventory_per_material", "max_storage_utilization",
        "mean_storage_utilization", "fastest_mode_share",
        "inventory_cost", "ordering_cost", "indirect_cost",
    ]

    out = {"NPS": len(solrows)}
    for k in keys:
        vals = np.asarray([r[k] for r in solrows], float)
        out[f"mean_{k}"] = float(np.mean(vals))
        out[f"min_{k}"] = float(np.min(vals))
        out[f"max_{k}"] = float(np.max(vals))
    return out, solrows


def make_run_list(stage: str, allprobs: Path, base_seeds: List[int]) -> List[Dict]:
    runs: List[Dict] = []

    if stage in ("structural", "all"):
        for sid, rfn, rsn, rfr, rsr, files in STRUCTURAL_GROUPS:
            for fname in files:
                for seed in base_seeds:
                    runs.append({
                        "stage": "structural",
                        "scenario_id": sid,
                        "instance_file": fname,
                        "instance_rep": infer_rep(fname),
                        "seed": seed,
                        "RFN": rfn, "RSN": rsn, "RFR": rfr, "RSR": rsr,
                        "IC": BASE_IC, "OC": BASE_OC, "CI": BASE_CI,
                        "storage_multiplier": BASE_STORAGE_MULT,
                        "_path": allprobs / fname,
                    })

    if stage in ("economic", "all"):
        # The three BBD centre rows must not repeat exactly the same stochastic
        # runs.  They use disjoint seed blocks while retaining the same number
        # of stochastic replications per design row.
        nseeds = len(base_seeds)
        center_count = 0
        for idx, coded in enumerate(BBD_CODED, 1):
            a, b, c = coded
            if coded == (0, 0, 0):
                center_count += 1
                if center_count == 1:
                    seeds = base_seeds
                elif center_count == 2:
                    seeds = [s + 100 for s in base_seeds]
                else:
                    seeds = [s + 200 for s in base_seeds]
            else:
                seeds = base_seeds

            for seed in seeds:
                runs.append({
                    "stage": "economic",
                    "scenario_id": f"E{idx:02d}",
                    "instance_file": ECONOMIC_INSTANCE,
                    "instance_rep": infer_rep(ECONOMIC_INSTANCE),
                    "seed": seed,
                    "RFN": float("nan"), "RSN": float("nan"),
                    "RFR": float("nan"), "RSR": float("nan"),
                    "IC": IC_MAP[a], "OC": OC_MAP[b], "CI": CI_MAP[c],
                    "storage_multiplier": BASE_STORAGE_MULT,
                    "_path": allprobs / ECONOMIC_INSTANCE,
                })

    if stage in ("storage", "all"):
        for lam in STORAGE_LEVELS:
            for fname in STORAGE_INSTANCES:
                for seed in base_seeds:
                    runs.append({
                        "stage": "storage",
                        "scenario_id": f"L{lam:.2f}",
                        "instance_file": fname,
                        "instance_rep": infer_rep(fname),
                        "seed": seed,
                        # j3056 family: RFN=1, RSN=1, RFR=.5, RSR=1
                        "RFN": 1.00, "RSN": 1.00, "RFR": 0.50, "RSR": 1.00,
                        "IC": BASE_IC, "OC": BASE_OC, "CI": BASE_CI,
                        "storage_multiplier": lam,
                        "_path": allprobs / fname,
                    })

    return runs


RUN_FIELDS = [
    "stage","scenario_id","instance_file","instance_rep","seed",
    "RFN","RSN","RFR","RSR","IC","OC","CI","storage_multiplier",
    "storage_capacities","actual_nfe","runtime_s","NPS",
    "mean_F1","min_F1","max_F1",
    "mean_F2","min_F2","max_F2",
    "mean_order_count","min_order_count","max_order_count",
    "mean_avg_total_inventory","min_avg_total_inventory","max_avg_total_inventory",
    "mean_mean_inventory_per_material","min_mean_inventory_per_material","max_mean_inventory_per_material",
    "mean_max_storage_utilization","min_max_storage_utilization","max_max_storage_utilization",
    "mean_mean_storage_utilization","min_mean_storage_utilization","max_mean_storage_utilization",
    "mean_fastest_mode_share","min_fastest_mode_share","max_fastest_mode_share",
    "mean_inventory_cost","min_inventory_cost","max_inventory_cost",
    "mean_ordering_cost","min_ordering_cost","max_ordering_cost",
    "mean_indirect_cost","min_indirect_cost","max_indirect_cost",
]

FRONT_FIELDS = [
    "stage","scenario_id","instance_file","instance_rep","seed","point",
    "RFN","RSN","RFR","RSR","IC","OC","CI","storage_multiplier",
    "F1","F2","order_count","avg_total_inventory",
    "mean_inventory_per_material","max_storage_utilization",
    "mean_storage_utilization","fastest_mode_share",
    "inventory_cost","ordering_cost","indirect_cost",
]


def completed_keys(run_csv: Path):
    done = set()
    if not run_csv.exists():
        return done
    with run_csv.open(newline="") as fh:
        for r in csv.DictReader(fh):
            done.add((r["stage"], r["scenario_id"], r["instance_file"], int(r["seed"])))
    return done


def preflight(runs: List[Dict]):
    missing = sorted({str(r["_path"]) for r in runs if not Path(r["_path"]).exists()})
    if missing:
        print("\nMISSING INSTANCE FILES:")
        for x in missing:
            print("  ", x)
        raise SystemExit(
            "\nPreflight failed. Place the missing .mm files in Allprobs/ "
            "or edit the filenames at the top of this script."
        )


def execute(runs: List[Dict], outdir: Path):
    run_csv = outdir / "runs_raw.csv"
    front_csv = outdir / "fronts_raw.csv"
    done = completed_keys(run_csv)

    total = len(runs)
    for idx, r in enumerate(runs, 1):
        key = (r["stage"], r["scenario_id"], r["instance_file"], int(r["seed"]))
        if key in done:
            print(f"[{idx}/{total}] SKIP {key}")
            continue

        print(
            f"[{idx}/{total}] {r['stage']} {r['scenario_id']} "
            f"{r['instance_file']} seed={r['seed']}",
            flush=True,
        )

        inst = parse_instance(
            Path(r["_path"]), IC=float(r["IC"]), OC=float(r["OC"]), CI=float(r["CI"])
        )
        set_storage_multiplier(inst, float(r["storage_multiplier"]))

        params = ns.NSGAIIParams(
            pop_size=POP_SIZE,
            max_evals=NFE_MAX,
            p_cross=P_CROSS,
            p_mut=P_MUT,
            p_mut_decay=P_MUT_DECAY,
            p_mode=P_MODE,
            seed=int(r["seed"]),
        )

        t0 = time.perf_counter()
        front, history = ns.run_nsga2(inst, params, verbose=False)
        runtime = time.perf_counter() - t0
        actual_nfe = int(history[-1]["nfe"]) if history else POP_SIZE

        if actual_nfe != NFE_MAX:
            raise RuntimeError(
                f"NFE mismatch: {actual_nfe} instead of {NFE_MAX} "
                f"for {r['scenario_id']} {r['instance_file']} seed={r['seed']}"
            )
        if not front:
            raise RuntimeError(
                f"Empty feasible Pareto front for {r['scenario_id']} "
                f"{r['instance_file']} seed={r['seed']}"
            )

        summary, solrows = summarize_front(inst, front)

        base = {
            "stage": r["stage"],
            "scenario_id": r["scenario_id"],
            "instance_file": r["instance_file"],
            "instance_rep": r["instance_rep"],
            "seed": r["seed"],
            "RFN": r["RFN"], "RSN": r["RSN"], "RFR": r["RFR"], "RSR": r["RSR"],
            "IC": r["IC"], "OC": r["OC"], "CI": r["CI"],
            "storage_multiplier": r["storage_multiplier"],
        }

        append_csv(run_csv, RUN_FIELDS, {
            **base,
            "storage_capacities": storage_capacities_string(inst),
            "actual_nfe": actual_nfe,
            "runtime_s": runtime,
            **summary,
        })

        for j, s in enumerate(solrows, 1):
            append_csv(front_csv, FRONT_FIELDS, {
                **base,
                "point": j,
                **s,
            })


def summarize_outputs(outdir: Path):
    p = outdir / "runs_raw.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)

    # Run-level CSV already avoids weighting a run by the number of Pareto points.
    response_cols = [
        "NPS",
        "mean_F1","mean_F2","mean_order_count","mean_avg_total_inventory",
        "mean_mean_inventory_per_material","mean_max_storage_utilization",
        "mean_mean_storage_utilization","mean_fastest_mode_share",
        "mean_inventory_cost","mean_ordering_cost","mean_indirect_cost","runtime_s",
    ]

    # Scenario summary: mean/SD across stochastic runs (and benchmark replicates
    # for structural/storage scenarios).
    scen_rows = []
    group_cols = [
        "stage","scenario_id","RFN","RSN","RFR","RSR",
        "IC","OC","CI","storage_multiplier"
    ]
    for keys, g in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n_runs"] = len(g)
        for c in response_cols:
            x = g[c].astype(float)
            row[f"{c}_mean"] = x.mean()
            row[f"{c}_sd"] = x.std(ddof=1)
            row[f"{c}_median"] = x.median()
        scen_rows.append(row)
    scen = pd.DataFrame(scen_rows)
    scen.to_csv(outdir / "scenario_summary.csv", index=False)

    # Structural marginal effects, computed from run-level summaries.
    struct = df[df.stage == "structural"].copy()
    effect_rows = []
    if len(struct):
        for factor in ["RFN","RFR","RSR"]:
            for level, g in struct.groupby(factor):
                row = {"stage":"structural","factor":factor,"level":level,"n_runs":len(g)}
                for c in response_cols:
                    row[f"{c}_mean"] = g[c].astype(float).mean()
                    row[f"{c}_sd"] = g[c].astype(float).std(ddof=1)
                effect_rows.append(row)

    # Economic marginal effects. Center repetitions remain separate design rows
    # in the raw data but are pooled naturally by factor level here.
    econ = df[df.stage == "economic"].copy()
    if len(econ):
        for factor in ["IC","OC","CI"]:
            for level, g in econ.groupby(factor):
                row = {"stage":"economic","factor":factor,"level":level,"n_runs":len(g)}
                for c in response_cols:
                    row[f"{c}_mean"] = g[c].astype(float).mean()
                    row[f"{c}_sd"] = g[c].astype(float).std(ddof=1)
                effect_rows.append(row)

    # Storage-level effects.
    stor = df[df.stage == "storage"].copy()
    if len(stor):
        for level, g in stor.groupby("storage_multiplier"):
            row = {"stage":"storage","factor":"storage_multiplier","level":level,"n_runs":len(g)}
            for c in response_cols:
                row[f"{c}_mean"] = g[c].astype(float).mean()
                row[f"{c}_sd"] = g[c].astype(float).std(ddof=1)
            effect_rows.append(row)

    pd.DataFrame(effect_rows).to_csv(outdir / "factor_effects.csv", index=False)

    print("\nSummary files updated:")
    print(" ", outdir / "scenario_summary.csv")
    print(" ", outdir / "factor_effects.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=["structural","economic","storage","all"],
        default="all",
        help="Which sensitivity experiment to run."
    )
    ap.add_argument("--allprobs", default="Allprobs")
    ap.add_argument("--outdir", default="sensitivity_results")
    ap.add_argument(
        "--seeds",
        default="1-20",
        help="Base stochastic seeds, e.g. '1-20' or '1,2,3'."
    )
    ap.add_argument(
        "--summarize-only",
        action="store_true",
        help="Do not run algorithms; rebuild summaries from runs_raw.csv."
    )
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summarize_outputs(outdir)
        return

    seeds = parse_seed_spec(args.seeds)
    runs = make_run_list(args.stage, Path(args.allprobs), seeds)
    preflight(runs)

    print("=" * 78)
    print("MM-RCPSMOP-LSS SENSITIVITY EXPERIMENTS")
    print(f"Stage       : {args.stage}")
    print(f"Runs queued : {len(runs)}")
    print(f"NSGA-II     : pop={POP_SIZE}, pc={P_CROSS}, pm={P_MUT}, p_mode={P_MODE}")
    print(f"NFE/run     : {NFE_MAX}")
    print(f"Output      : {outdir}")
    print("=" * 78)

    execute(runs, outdir)
    summarize_outputs(outdir)


if __name__ == "__main__":
    main()
