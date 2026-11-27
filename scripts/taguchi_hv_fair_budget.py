"""Taguchi/DOE tuning with hypervolume under a common NFE budget.

Revision goals
--------------
1. Replace the old MID/SNS response with normalized 2-D hypervolume (HV).
2. Hold objective-function evaluations fixed across all parameter treatments.
3. Save every Pareto point so HV can be recomputed without rerunning algorithms.
4. Remove maximum iterations as a tuning factor; iterations are induced by NFE/population.

Default tuning instance: j3010_2.mm (32 activities incl. dummies, 3 modes,
2 renewable and 2 nonrenewable resources), matching the 32-3-2-2 scale.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import Mm_rcpsmop_nsga2_fairhv as ns
import Mm_rcpsmop_mogwo_fairhv as mg
from mm_rcpsmop_metrics_fair import pooled_bounds, compute_hv_2d, larger_better_sn

NFE_DEFAULT = 15000
SEEDS_DEFAULT = [42, 123, 321]
REF_POINT = (1.1, 1.1)

# Standard L9(3^3) orthogonal array for NSGA-II factors:
# population size, crossover probability, AL-mutation probability.
NSGA_LEVELS = {
    "pop_size": [50, 100, 150],
    "p_cross":  [0.7, 0.8, 0.9],
    "p_mut":    [0.2, 0.3, 0.4],
}
L9 = [
    (1, 1, 1),
    (1, 2, 2),
    (1, 3, 3),
    (2, 1, 2),
    (2, 2, 3),
    (2, 3, 1),
    (3, 1, 3),
    (3, 2, 1),
    (3, 3, 2),
]

MOGWO_LEVELS = {
    "n_wolves":    [50, 100, 150],
    "archive_size": [50, 100, 150],
}


def nsga_design() -> List[Dict]:
    rows = []
    for trial, (a, b, c) in enumerate(L9, 1):
        rows.append({
            "trial": trial,
            "pop_size": NSGA_LEVELS["pop_size"][a-1],
            "p_cross": NSGA_LEVELS["p_cross"][b-1],
            "p_mut": NSGA_LEVELS["p_mut"][c-1],
        })
    return rows


def mogwo_design() -> List[Dict]:
    rows = []
    trial = 0
    for nw in MOGWO_LEVELS["n_wolves"]:
        for arc in MOGWO_LEVELS["archive_size"]:
            trial += 1
            rows.append({"trial": trial, "n_wolves": nw, "archive_size": arc})
    return rows


def find_instance(arg: str | None) -> Path:
    candidates = []
    if arg:
        candidates.append(Path(arg))
    here = Path(__file__).resolve().parent
    candidates += [here / "Allprobs" / "j3010_2.mm", here / "j3010_2.mm"]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        "Tuning instance not found. Pass --instance /path/to/j3010_2.mm "
        "(or another chosen 32-3-2-2 tuning instance)."
    )


def read_completed(path: Path) -> set:
    if not path.exists():
        return set()
    out = set()
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.add((r["algorithm"], int(r["trial"]), int(r["rep"])))
    return out


def append_rows(path: Path, fieldnames: List[str], rows: Iterable[Dict]):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        for row in rows:
            w.writerow(row)
        fh.flush()


def load_fronts(fronts_csv: Path, algorithm: str) -> Dict[Tuple[int,int], List[Tuple[float,float]]]:
    data: Dict[Tuple[int,int], List[Tuple[float,float]]] = defaultdict(list)
    if not fronts_csv.exists():
        return data
    with fronts_csv.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["algorithm"] != algorithm:
                continue
            data[(int(r["trial"]), int(r["rep"]))].append(
                (float(r["F1"]), float(r["F2"]))
            )
    return data


def run_nsga_trial(instance: Path, row: Dict, rep: int, seed: int,
                   nfe: int):
    inst = ns.parse_mm_file(
        str(instance), CI=20.0,
        OC_mat={1:100.0, 2:100.0, 3:100.0},
        IC_mat={1:2.0, 2:2.0, 3:2.0},
    )
    params = ns.NSGAIIParams(
        pop_size=row["pop_size"], max_evals=nfe,
        p_cross=row["p_cross"], p_mut=row["p_mut"],
        p_mut_decay=0.99, p_mode=0.30, seed=seed,
    )
    t0 = time.perf_counter()
    front, history = ns.run_nsga2(inst, params, verbose=False)
    runtime = time.perf_counter() - t0
    actual_nfe = history[-1]["nfe"] if history else row["pop_size"]
    return front, runtime, actual_nfe


def run_mogwo_trial(instance: Path, row: Dict, rep: int, seed: int,
                    nfe: int):
    inst = mg.parse_mm_file(
        str(instance), CI=20.0,
        OC_mat={1:100.0, 2:100.0, 3:100.0},
        IC_mat={1:2.0, 2:2.0, 3:2.0},
    )
    params = mg.MOGWOParams(
        n_wolves=row["n_wolves"], max_evals=nfe,
        archive_size=row["archive_size"], seed=seed,
    )
    t0 = time.perf_counter()
    front, history = mg.run_mogwo(inst, params, verbose=False)
    runtime = time.perf_counter() - t0
    actual_nfe = history[-1]["nfe"] if history else row["n_wolves"]
    return front, runtime, actual_nfe


def execute(algorithm: str, design: List[Dict], instance: Path, outdir: Path,
            seeds: List[int], nfe: int):
    runs_csv = outdir / "runs_raw.csv"
    fronts_csv = outdir / "fronts_raw.csv"
    completed = read_completed(runs_csv)

    run_fields = [
        "algorithm", "trial", "rep", "seed", "max_evals", "actual_nfe",
        "runtime_s", "front_size", "pop_size", "p_cross", "p_mut",
        "n_wolves", "archive_size",
    ]
    front_fields = ["algorithm", "trial", "rep", "seed", "point", "F1", "F2"]

    total = len(design) * len(seeds)
    done = 0
    for row in design:
        for rep, seed in enumerate(seeds, 1):
            key = (algorithm, row["trial"], rep)
            done += 1
            if key in completed:
                print(f"[{algorithm}] {done:02d}/{total} trial={row['trial']} rep={rep}: already complete")
                continue

            print(f"[{algorithm}] {done:02d}/{total} trial={row['trial']} rep={rep} seed={seed} ...", flush=True)
            if algorithm == "NSGAII":
                front, runtime, actual_nfe = run_nsga_trial(instance, row, rep, seed, nfe)
            else:
                front, runtime, actual_nfe = run_mogwo_trial(instance, row, rep, seed, nfe)

            append_rows(runs_csv, run_fields, [{
                "algorithm": algorithm, "trial": row["trial"], "rep": rep,
                "seed": seed, "max_evals": nfe, "actual_nfe": actual_nfe,
                "runtime_s": f"{runtime:.6f}", "front_size": len(front),
                "pop_size": row.get("pop_size", ""),
                "p_cross": row.get("p_cross", ""),
                "p_mut": row.get("p_mut", ""),
                "n_wolves": row.get("n_wolves", ""),
                "archive_size": row.get("archive_size", ""),
            }])
            append_rows(fronts_csv, front_fields, [
                {"algorithm": algorithm, "trial": row["trial"], "rep": rep,
                 "seed": seed, "point": i+1, "F1": c.F1, "F2": c.F2}
                for i, c in enumerate(front)
            ])
            print(f"    NFE={actual_nfe}, |PF|={len(front)}, runtime={runtime:.1f}s")


def postprocess(algorithm: str, design: List[Dict], outdir: Path, seeds: List[int]):
    fronts_csv = outdir / "fronts_raw.csv"
    fronts = load_fronts(fronts_csv, algorithm)
    expected = [(row["trial"], rep) for row in design for rep in range(1, len(seeds)+1)]
    missing = [k for k in expected if k not in fronts]
    if missing:
        print(f"[{algorithm}] Postprocess skipped: {len(missing)} fronts are missing.")
        return None

    b = pooled_bounds(fronts.values())
    hv_by_run = {k: compute_hv_2d(front, b, REF_POINT) for k, front in fronts.items()}

    # Per-treatment HV and S/N.
    summary_rows = []
    for row in design:
        vals = [hv_by_run[(row["trial"], rep)] for rep in range(1, len(seeds)+1)]
        sr = dict(row)
        sr.update({
            "mean_HV": statistics.mean(vals),
            "sd_HV": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "SN_larger_better": larger_better_sn(vals),
        })
        summary_rows.append(sr)

    summary_csv = outdir / f"{algorithm.lower()}_taguchi_summary.csv"
    fields = list(summary_rows[0].keys())
    with summary_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(summary_rows)

    # Main effects and selected level using maximum mean S/N.
    factors = (["pop_size", "p_cross", "p_mut"] if algorithm == "NSGAII"
               else ["n_wolves", "archive_size"])
    effect_rows = []
    selected = {}
    for factor in factors:
        levels = sorted({row[factor] for row in design})
        level_stats = []
        for level in levels:
            subset = [r for r in summary_rows if r[factor] == level]
            mean_hv = statistics.mean(r["mean_HV"] for r in subset)
            mean_sn = statistics.mean(r["SN_larger_better"] for r in subset)
            level_stats.append((level, mean_hv, mean_sn))
            effect_rows.append({
                "factor": factor, "level": level,
                "mean_HV": mean_hv, "mean_SN": mean_sn,
            })
        selected[factor] = max(level_stats, key=lambda x: x[2])[0]

    effects_csv = outdir / f"{algorithm.lower()}_main_effects.csv"
    with effects_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["factor", "level", "mean_HV", "mean_SN"])
        w.writeheader(); w.writerows(effect_rows)

    selected_payload = {
        "algorithm": algorithm,
        "criterion": "maximum mean Taguchi larger-the-better S/N based on normalized HV",
        "reference_point": list(REF_POINT),
        "bounds": b.__dict__,
        "selected": selected,
    }
    (outdir / f"{algorithm.lower()}_selected.json").write_text(
        json.dumps(selected_payload, indent=2)
    )

    print(f"\n[{algorithm}] pooled bounds = {b}")
    print(f"[{algorithm}] selected settings = {selected}")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default=None,
                    help="Path to tuning .mm instance (default searches for j3010_2.mm)")
    ap.add_argument("--algorithm", choices=["nsga", "mogwo", "both"], default="both")
    ap.add_argument("--nfe", type=int, default=NFE_DEFAULT)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--outdir", default="taguchi_hv_results")
    args = ap.parse_args()

    instance = find_instance(args.instance)
    seeds = SEEDS_DEFAULT[:args.reps]
    if args.reps > len(SEEDS_DEFAULT):
        seeds = SEEDS_DEFAULT + [1000+i for i in range(args.reps-len(SEEDS_DEFAULT))]
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Instance : {instance}")
    print(f"NFE/run  : {args.nfe}")
    print(f"Seeds    : {seeds}")
    print(f"Output   : {outdir}\n")

    if args.algorithm in ("nsga", "both"):
        design = nsga_design()
        execute("NSGAII", design, instance, outdir, seeds, args.nfe)
        postprocess("NSGAII", design, outdir, seeds)

    if args.algorithm in ("mogwo", "both"):
        design = mogwo_design()
        execute("MOGWO", design, instance, outdir, seeds, args.nfe)
        postprocess("MOGWO", design, outdir, seeds)


if __name__ == "__main__":
    main()
