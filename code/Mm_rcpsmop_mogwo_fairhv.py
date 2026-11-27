"""
=============================================================================
MOGWO  for  MM-RCPSMOP-LSS — fair-budget revision
Multi-Mode Resource-Constrained Project Scheduling and Material Ordering
Problem with Storage Space Constraints
=============================================================================
Based on:
  Mirjalili et al. (2016) "Multi-objective grey wolf optimizer: A novel
  algorithm for multi-criterion optimization."
  Expert Systems with Applications, 47, 106-119.

ENCODING  — identical to the NSGA-II companion file
----------------------------------------------------
Each wolf carries the SAME (2 + K) × N chromosome as the NSGA-II:

  AL  : Activity List  — permutation of activity IDs 1..N
  MA  : Mode Assignment — mode for each AL position
  OP  : Ordering Plan  — K rows, OP[k-1][pos] = responsible position j ≤ pos

The SGS decoder (decode()), ProjectInstance, and parse_mm_file() are
identical to the NSGA-II module.  The only difference is the search
operator: instead of crossover + mutation, wolves update their AL/MA/OP
by blending toward three archive leaders (alpha, beta, delta).

GWO POSITION UPDATE FOR PERMUTATION CHROMOSOMES
------------------------------------------------
Standard GWO moves a continuous vector toward alpha/beta/delta.
For permutation + integer chromosomes we use the "discrete GWO" approach:

  AL update  : Build a new AL by mixing positions from alpha, beta, delta
               using a probability proportional to (1/a) per leader,
               then filling gaps in topological order.

  MA update  : For each position, pick mode from alpha/beta/delta with
               equal probability, then apply small random mode flip with
               probability a/2 (decreases as a → 0).

  OP update  : For each (k, pos), blend the responsible position from
               alpha/beta/delta (same leader probabilities as MA), with
               a small probability of generating a fresh random OP entry.

The convergence parameter a decreases linearly from 2 → 0 over iterations,
exactly as in continuous GWO — it controls exploration vs exploitation.

PARETO ARCHIVE
--------------
A fixed-size archive stores non-dominated solutions with crowding-distance
pruning (identical mechanism to NSGA-II's Pareto front management).
Three leaders alpha/beta/delta are drawn from the archive via
crowding-distance roulette — favouring well-spread leaders.

CONVENTIONS  (consistent with NSGA-II and Gurobi model)
---------------------------------------------------------
  Activities : 1 .. N       (1 = supersource, N = supersink)
  Modes      : 1 .. M_i     per activity i
  Materials  : k = 1 .. K   (= PSPLIB nonrenewable resources N1..NNR)
  Time       : t = 0, 1, ..., T
=============================================================================
"""

from __future__ import annotations
import os
import re
import math
import copy
import random
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set


# =============================================================================
# 0.  PROJECT INSTANCE  (identical to NSGA-II module)
# =============================================================================

@dataclass
class ProjectInstance:
    """
    Container for all MM-RCPSMOP-SSC parameters.
    Materials k = 1..K  are the PSPLIB nonrenewable resources N1..NNR.
    Renewable resources j = 1..JR are NOT materials.
    """
    N:      int
    JR:     int
    NR:     int
    T:      int
    modes:  Dict[int, List[int]]
    d:      Dict[Tuple[int,int], int]
    req_R:  Dict[Tuple[int,int,int], int]
    req_NR: Dict[Tuple[int,int,int], int]
    R_R:    Dict[int, int]
    R_NR:   Dict[int, int]
    E:      List[Tuple[int,int]]
    OC_mat: Dict[int, float] = field(default_factory=dict)
    IC_mat: Dict[int, float] = field(default_factory=dict)
    CI:     float            = 20.0
    K:      int              = 0
    r:      Dict[Tuple[int,int,int], float] = field(default_factory=dict)
    S:      Dict[int, float]                = field(default_factory=dict)
    OC:     Dict[int, float]                = field(default_factory=dict)
    IC:     Dict[int, float]                = field(default_factory=dict)

    def __post_init__(self):
        self.K = self.NR
        for k in range(1, self.K + 1):
            for i in self.modes:
                for m in self.modes[i]:
                    self.r[i, k, m] = float(self.req_NR.get((i, k, m), 0))
            max_demand = max(
                (self.req_NR.get((i, k, m), 0)
                 for i in self.modes for m in self.modes[i]), default=0)
            self.S[k]  = math.ceil(max_demand * 1.05)
            self.OC[k] = self.OC_mat.get(k, 50.0)
            self.IC[k] = self.IC_mat.get(k, 2.0)

    @property
    def successors(self) -> Dict[int, List[int]]:
        if not hasattr(self, '_succ'):
            self._succ: Dict[int, List[int]] = {i: [] for i in range(1, self.N+1)}
            for (i, j) in self.E:
                self._succ[i].append(j)
        return self._succ

    @property
    def predecessors(self) -> Dict[int, List[int]]:
        if not hasattr(self, '_pred'):
            self._pred: Dict[int, List[int]] = {i: [] for i in range(1, self.N+1)}
            for (i, j) in self.E:
                self._pred[j].append(i)
        return self._pred


# =============================================================================
# 1.  PSPLIB .mm PARSER  (identical to NSGA-II module)
# =============================================================================

def parse_mm_file(
    filepath: str,
    CI:     float = 20.0,
    OC_mat: Optional[Dict[int, float]] = None,
    IC_mat: Optional[Dict[int, float]] = None,
) -> ProjectInstance:
    OC_mat = OC_mat or {}
    IC_mat = IC_mat or {}

    with open(filepath, 'r') as fh:
        raw = fh.read()
    raw = raw.replace('\t', '  ')   # normalise tabs → spaces (MMLIB large instances)
    lines = [ln.strip() for ln in raw.splitlines()]

    N = T = JR = NR = 0
    for ln in lines:
        m = re.match(r'jobs\s*\(incl\.\s*supersource/sink\s*\)\s*:\s*(\d+)', ln)
        if m: N = int(m.group(1))
        m = re.match(r'horizon\s*:\s*(\d+)', ln)
        if m: T = int(m.group(1))
        m = re.match(r'-\s*renewable\s*:\s*(\d+)', ln)
        if m: JR = int(m.group(1))
        m = re.match(r'-\s*nonrenewable\s*:\s*(\d+)', ln)
        if m: NR = int(m.group(1))

    modes_count: Dict[int, int] = {}
    E: List[Tuple[int,int]] = []
    in_prec = False
    for ln in lines:
        if 'PRECEDENCE RELATIONS' in ln: in_prec = True; continue
        if in_prec and ln.startswith('*'): in_prec = False; continue
        if in_prec and re.match(r'jobnr', ln, re.IGNORECASE): continue
        if in_prec and ln:
            parts = ln.split()
            if len(parts) >= 3:
                job = int(parts[0]); nmodes = int(parts[1]); nsucc = int(parts[2])
                modes_count[job] = nmodes
                for s in range(nsucc):
                    E.append((job, int(parts[3+s])))

    new_job_cols = 3 + JR + NR
    d: Dict[Tuple[int,int], int]       = {}
    req_R: Dict[Tuple[int,int,int], int] = {}
    req_NR: Dict[Tuple[int,int,int], int] = {}
    in_req = False; cur_job = None
    for ln in lines:
        if 'REQUESTS/DURATIONS' in ln: in_req = True; continue
        if in_req and ln.startswith('*'): in_req = False; continue
        if in_req and (re.match(r'jobnr', ln, re.IGNORECASE) or ln.startswith('---')): continue
        if in_req and ln:
            parts = ln.split()
            if not parts: continue
            try: first = int(parts[0])
            except ValueError: continue
            if first in modes_count and len(parts) >= new_job_cols:
                cur_job = first; mode = int(parts[1]); dur = int(parts[2]); res = list(map(int, parts[3:]))
            else:
                if cur_job is None: continue
                mode = int(parts[0]); dur = int(parts[1]); res = list(map(int, parts[2:]))
            d[cur_job, mode] = dur
            for j in range(1, JR+1):
                req_R[cur_job, j, mode]  = res[j-1] if j-1 < len(res) else 0
            for l in range(1, NR+1):
                idx = JR + l - 1
                req_NR[cur_job, l, mode] = res[idx] if idx < len(res) else 0

    R_R: Dict[int,int] = {}; R_NR: Dict[int,int] = {}
    in_avail = False
    for ln in lines:
        if 'RESOURCEAVAILABILITIES' in ln.upper().replace(' ', ''): in_avail = True; continue
        if in_avail and re.match(r'R\s*\d', ln): continue
        if in_avail and ln and not ln.startswith('*'):
            vals = list(map(int, ln.split()))
            for j in range(1, JR+1): R_R[j] = vals[j-1]
            for l in range(1, NR+1): R_NR[l] = vals[JR+l-1]
            in_avail = False

    modes = {job: list(range(1, modes_count.get(job, 1)+1)) for job in range(1, N+1)}
    return ProjectInstance(
        N=N, JR=JR, NR=NR, T=T,
        modes=modes, d=d, req_R=req_R, req_NR=req_NR,
        R_R=R_R, R_NR=R_NR, E=E,
        OC_mat=OC_mat, IC_mat=IC_mat, CI=CI,
    )


# =============================================================================
# 2.  CHROMOSOME  (identical structure to NSGA-II)
# =============================================================================

class Chromosome:
    """
    (2 + K) × N  matrix — identical to NSGA-II:
      AL  : activity list (permutation of 1..N)
      MA  : mode assignment per AL position
      OP  : ordering plan — K rows, OP[k-1][pos] = responsible position j ≤ pos
    """
    __slots__ = ('AL', 'MA', 'OP', 'F1', 'F2', 'rank', 'crowd', '_decoded')

    def __init__(self, AL: List[int], MA: List[int], OP: List[List[int]]):
        self.AL  = AL
        self.MA  = MA
        self.OP  = OP
        self.F1: float = float('inf')
        self.F2: float = float('inf')
        self.rank:  int   = 0
        self.crowd: float = 0.0
        self._decoded: Optional[Dict] = None

    def copy(self) -> 'Chromosome':
        c = Chromosome(self.AL[:], self.MA[:], [op[:] for op in self.OP])
        c.F1 = self.F1; c.F2 = self.F2
        c.rank = self.rank; c.crowd = self.crowd
        c._decoded = copy.deepcopy(self._decoded)
        return c

    def constraint_violation(self) -> float:
        d = self._decoded or {}
        if d.get('feasible', True):
            return 0.0
        return (
            1_000_000.0 * float(d.get('n_storage_violations', 0))
            + 100_000.0 * float(d.get('nr_violations', 0))
            + 1_000.0 * float(d.get('nr_excess', 0.0))
            + 10_000.0 * float(d.get('horizon_violations', 0))
            + 100.0 * float(d.get('horizon_excess', 0.0))
        )

    def dominates(self, other: 'Chromosome') -> bool:
        """Deb-style constraint dominance followed by Pareto dominance."""
        fs = bool((self._decoded or {}).get('feasible', True))
        fo = bool((other._decoded or {}).get('feasible', True))
        if fs and not fo:
            return True
        if not fs and fo:
            return False
        if not fs and not fo:
            return self.constraint_violation() < other.constraint_violation() - 1e-12
        return (self.F1 <= other.F1 and self.F2 <= other.F2 and
                (self.F1 < other.F1 or self.F2 < other.F2))


# =============================================================================
# 3.  SGS DECODER  (identical to NSGA-II module)
# =============================================================================

def decode(chrom: Chromosome, inst: ProjectInstance) -> Dict:
    """
    SGS decoder for MM-RCPSMOP-SSC.

    Inventory model
    ---------------
    Two raw arrays (not propagated):
      receipt[k][t]  = total material k received at exactly period t
      consume[k][t]  = total material k consumed during period t
                       (rate u = r[i,k,m]/d[i,m] per period while active)

    Committed inventory after receipts at t, before consuming t:
      inv_at(k,t) = sum(receipt[k][0..t]) - sum(consume[k][0..t-1])

    Storage feasibility check (CORRECT)
    ------------------------------------
    When scheduling activity act (mode m, duration dur) with:
      t_order = time the order for material k is placed
      t_start = activity start time

    The check must verify that adding qty to receipt[k][t_order] does NOT
    cause inv_at(k,t) > S[k] for ANY t in [t_order, T].
    The activity own gradual consumption is included in the check:
      max over t in [t_order,T] of:
        committed_inv(k,t) + qty - min(max(t-t_start+1,0), dur)*u <= S[k]

    If no (t_order, t_start) pair satisfies this, the chromosome is infeasible.
    Mark it infeasible and add a large PENALTY to F2.
    """
    N   = inst.N
    K   = inst.K
    T   = inst.T
    AL  = chrom.AL
    MA  = chrom.MA
    OP  = chrom.OP

    pos_to_act = AL
    mode: Dict[int, int] = {act: MA[pos] for pos, act in enumerate(AL)}

    # Renewable resource availability
    res_avail: Dict[int, List[float]] = {
        j: [float(inst.R_R[j])] * (T + 2) for j in range(1, inst.JR + 1)
    }

    # Raw inventory arrays
    receipt: List[List[float]] = [[0.0] * (T + 2) for _ in range(K + 1)]
    consume: List[List[float]] = [[0.0] * (T + 2) for _ in range(K + 1)]

    # ── Cumulative inventory: cum_inv[k][t] = sum(receipt[k][0..t])
    #                                        - sum(consume[k][0..t-1])
    # Maintained incrementally — updated in O(T) after each activity commit.
    # Replaces the O(T) inv_at() call inside storage_ok(), reducing
    # storage_ok() from O(T²) to O(T).
    cum_inv: List[List[float]] = [[0.0] * (T + 2) for _ in range(K + 1)]

    def _rebuild_cum_inv(k: int) -> None:
        """Recompute cum_inv[k] from scratch in O(T). Called after each commit."""
        running = 0.0
        for t in range(T + 2):
            running += receipt[k][t]
            cum_inv[k][t] = running
            running -= consume[k][t]

    def storage_ok(k: int, qty: float, t_order: int,
                   t_start: int, dur: int) -> bool:
        """
        True iff placing order of qty for material k at t_order,
        with activity starting at t_start (duration dur), keeps
        inventory within S[k] for ALL t in [t_order, T].

        Uses pre-computed cum_inv[k] — O(T) instead of O(T²).
        """
        if qty == 0.0:
            return True
        u = qty / dur if dur > 0 else 0.0
        sk = inst.S[k] + 1e-9
        for t in range(t_order, T + 1):
            periods_consumed = min(max(t - t_start, 0), dur)
            iv = cum_inv[k][t] + qty - periods_consumed * u
            if iv > sk:
                return False
        return True

    # Results
    start:       Dict[int, int]            = {}
    finish:      Dict[int, int]            = {}
    order_time:  Dict[Tuple[int,int], int] = {}
    new_orders:  set                        = set()
    nr_consumed: Dict[int, float]          = {k: 0.0 for k in range(1, K + 1)}
    n_storage_violations = 0
    feasible = True

    # SGS main loop — PARALLEL schedule generation scheme.
    # Process activities in AL priority order, but schedule each at its
    # EARLIEST FEASIBLE TIME (not forced by AL position).
    # This allows the algorithm to find shorter makespans by scheduling
    # high-priority activities as soon as their constraints are satisfied.
    for pos in range(N):
        act = pos_to_act[pos]
        m   = mode[act]
        dur = inst.d[act, m]

        # 1. Earliest start from precedence
        est = max((finish.get(p, 0) for p in inst.predecessors[act]), default=0)

        # 2. Earliest start from piggybacked orders
        for k in range(1, K + 1):
            if inst.r.get((act, k, m), 0.0) == 0.0:
                continue
            resp_pos = OP[k - 1][pos]
            if resp_pos < pos:
                est = max(est, start[pos_to_act[resp_pos]])

        # 3. Renewable resource feasibility — search from est
        def find_renew_start(t_lo: int) -> int:
            if dur == 0:
                return min(t_lo, T)
            t = t_lo
            while t + dur - 1 <= T:
                if all(
                    res_avail[j][tau] >= inst.req_R.get((act, j, m), 0)
                    for j in range(1, inst.JR + 1)
                    for tau in range(t, t + dur)
                ):
                    return t
                t += 1
            return T
        t_start = find_renew_start(est)

        # 4. Storage feasibility — stabilise t_start
        eff_ot:       Dict[int, int]  = {}
        is_new_order: Dict[int, bool] = {}

        for _it in range(T + 2):
            t_prev = t_start

            for k in range(1, K + 1):
                qty = inst.r.get((act, k, m), 0.0)
                if qty == 0.0:
                    eff_ot[k]       = t_start
                    is_new_order[k] = False
                    continue

                resp_pos = OP[k - 1][pos]

                if resp_pos < pos:
                    # Piggybacked order: fixed order time
                    t_recv = start[pos_to_act[resp_pos]]
                    if storage_ok(k, qty, t_recv, t_start, dur):
                        eff_ot[k]       = t_recv
                        is_new_order[k] = False
                    else:
                        # Break piggyback: try JIT at t_start, else delay
                        found = False
                        for t_try in range(t_start, T + 1):
                            if storage_ok(k, qty, t_try, t_try, dur):
                                t_start         = t_try
                                eff_ot[k]       = t_try
                                is_new_order[k] = True
                                found = True
                                break
                        if not found:
                            eff_ot[k]       = t_start
                            is_new_order[k] = True
                            n_storage_violations += 1
                            feasible = False
                else:
                    # New JIT order at t_start
                    found = False
                    for t_try in range(t_start, T + 1):
                        if storage_ok(k, qty, t_try, t_try, dur):
                            t_start         = t_try
                            eff_ot[k]       = t_try
                            is_new_order[k] = True
                            found = True
                            break
                    if not found:
                        eff_ot[k]       = t_start
                        is_new_order[k] = True
                        n_storage_violations += 1
                        feasible = False

            # Re-check renewable after t_start change
            t_start = find_renew_start(t_start)

            if t_start == t_prev:
                break

        # 5. Commit
        start[act]  = t_start
        finish[act] = t_start + dur

        for tau in range(t_start, min(t_start + dur, T + 2)):
            for j in range(1, inst.JR + 1):
                res_avail[j][tau] -= inst.req_R.get((act, j, m), 0)

        for k in range(1, K + 1):
            qty = inst.r.get((act, k, m), 0.0)
            ot  = eff_ot.get(k, t_start)
            order_time[act, k] = ot
            if qty > 0.0:
                ot = min(ot, T)                 # clamp: receipt array is size T+2
                order_time[act, k] = ot         # update with clamped value
                receipt[k][ot] += qty
                if dur > 0:
                    u = qty / dur
                    for tau in range(t_start, min(t_start + dur, T + 2)):
                        consume[k][tau] += u
                nr_consumed[k] += qty
                _rebuild_cum_inv(k)   # O(T) — keeps cum_inv consistent
                if is_new_order.get(k, True):
                    new_orders.add((k, ot))

    # NR global budget check — penalty only, no repair
    # Repair was removed because it modified mode[] without rebuilding the
    # schedule, producing an inconsistent state (wrong start times, renewable
    # usage, and inventory for the new modes). Infeasible chromosomes are
    # instead heavily penalised so NSGA-II evolves away from them naturally.
    nr_violations  = 0
    nr_excess      = 0.0
    for k in range(1, K + 1):
        if nr_consumed[k] > inst.R_NR[k] + 1e-6:
            nr_violations += 1
            nr_excess     += nr_consumed[k] - inst.R_NR[k]
            feasible       = False

    # Horizon feasibility: all activities must finish within T
    # (dummy activities with dur=0 are exempt)
    horizon_violations = 0
    horizon_excess     = 0.0   # total excess time beyond T
    for act in range(1, N + 1):
        if act not in start:
            continue
        dur_act = inst.d[act, mode[act]]
        fin_act = start[act] + dur_act
        if dur_act > 0 and fin_act > T + 1e-6:
            horizon_violations += 1
            horizon_excess += fin_act - T
            feasible = False

    # Build inventory profile
    makespan = start.get(N, T)
    inventory: Dict[Tuple[int,int], float] = {}
    for k in range(1, K + 1):
        running = 0.0
        for t in range(0, T + 1):
            running += receipt[k][t]
            inventory[k, t] = max(running, 0.0)
            running -= consume[k][t]

    # Objectives
    inv_cost = sum(inventory[k, t] * inst.IC[k]
                   for k in range(1, K + 1) for t in range(0, T + 1))
    ord_cost = sum(inst.OC[k] for (k, _t) in new_orders)
    ind_cost = float(makespan) * inst.CI
    # Penalty: large fixed term + proportional excess for each violation type.
    # NR budget violations use the highest penalty so that any infeasible
    # solution is strongly dominated and driven out of the Pareto front.
    # The per-unit excess term ensures finer discrimination between
    # solutions that violate by different amounts.
    penalty  = (1e8 * nr_violations           # C12: global material budget (hard)
                + 1e6 * nr_excess             # proportional NR excess
                + 1e6 * n_storage_violations  # C10: storage capacity
                + 1e4 * horizon_violations    # horizon
                + 1e3 * horizon_excess)

    return {
        'start':      start,
        'mode':       mode,
        'order_time': order_time,
        'inventory':  inventory,
        'F1':         float(makespan),
        'F2':         inv_cost + ord_cost + ind_cost + penalty,
        'feasible':   feasible,
        'n_storage_violations': n_storage_violations,
        'nr_violations':        nr_violations,
        'nr_excess':            nr_excess,
        'horizon_violations':   horizon_violations,
        'horizon_excess':       horizon_excess,
    }


def evaluate(chrom: Chromosome, inst: ProjectInstance) -> None:
    result     = decode(chrom, inst)
    chrom.F1   = result['F1']
    chrom.F2   = result['F2']
    chrom._decoded = result


# =============================================================================
# 4.  CHROMOSOME INITIALISATION  (identical helpers to NSGA-II)
# =============================================================================

def _random_activity_list(inst: ProjectInstance) -> List[int]:
    N    = inst.N
    pred = inst.predecessors
    in_deg = {i: len(pred[i]) for i in range(1, N + 1)}
    ready  = [i for i in range(1, N + 1) if in_deg[i] == 0]
    AL     = []
    scheduled: Set[int] = set()
    succ = inst.successors
    while ready:
        act = random.choice(ready)
        ready.remove(act)
        AL.append(act)
        scheduled.add(act)
        for s in succ[act]:
            in_deg[s] -= 1
            if in_deg[s] == 0:
                ready.append(s)
    return AL


def _latest_finish_times(inst: ProjectInstance) -> Dict[int, int]:
    N    = inst.N
    pred = inst.predecessors
    succ = inst.successors

    eft: Dict[int, int] = {i: 0 for i in range(1, N + 1)}
    in_deg = {i: len(pred[i]) for i in range(1, N + 1)}
    ready  = [i for i in range(1, N + 1) if in_deg[i] == 0]
    order  = []
    while ready:
        act = min(ready)
        ready.remove(act)
        order.append(act)
        min_dur = min(inst.d[act, m] for m in inst.modes[act])
        est = max((eft[p] for p in pred[act]), default=0)
        eft[act] = est + min_dur
        for s in succ[act]:
            in_deg[s] -= 1
            if in_deg[s] == 0:
                ready.append(s)

    makespan_lb = eft[N]
    lst: Dict[int, int] = {N: makespan_lb}
    for act in reversed(order):
        if act == N:
            lst[act] = makespan_lb
        lft_act = min((lst[s] for s in succ[act]), default=makespan_lb)
        min_dur = min(inst.d[act, m] for m in inst.modes[act])
        lst[act] = lft_act - min_dur

    float_val: Dict[int, int] = {}
    for act in order:
        est = max((eft[p] for p in pred[act]), default=0)
        float_val[act] = lst[act] - est

    return float_val


def _biased_activity_list(inst: ProjectInstance,
                           bias: float = 0.5) -> List[int]:
    N          = inst.N
    pred       = inst.predecessors
    succ       = inst.successors
    float_val  = _latest_finish_times(inst)

    in_deg = {i: len(pred[i]) for i in range(1, N + 1)}
    ready  = [i for i in range(1, N + 1) if in_deg[i] == 0]
    AL     = []

    while ready:
        if random.random() < bias:
            act = min(ready, key=lambda x: float_val[x])
        else:
            act = random.choice(ready)
        ready.remove(act)
        AL.append(act)
        for s in succ[act]:
            in_deg[s] -= 1
            if in_deg[s] == 0:
                ready.append(s)

    return AL


def _build_order_plan_yan(
        AL: List[int], MA: List[int],
        inst: ProjectInstance,
        p_piggyback: float = 0.5) -> List[List[int]]:
    """
    Yan et al. OP generation procedure.

    For the i-th activity (pos) in the AL and material k:
      - Identify the responsible order slot of the (i-1)-th activity.
      - If adding qty to that slot keeps the total <= S[k]:
            with prob p_piggyback → piggyback on (i-1)'s slot
            with prob 1-p_piggyback → place a new independent order
      - If adding qty would exceed S[k]:
            MUST place a new independent order.

    Only the immediately preceding activity (pos-1) is ever the
    piggyback candidate — not any arbitrary earlier slot.
    """
    N = len(AL)
    K = inst.K
    OP = [[-1] * N for _ in range(K)]

    # slot_qty[k-1][pos] = total material k quantity committed to pos's order
    slot_qty = [[0.0] * N for _ in range(K)]

    for pos in range(N):
        act = AL[pos]
        m   = MA[pos]

        for k in range(1, K + 1):
            qty = inst.r.get((act, k, m), 0.0)

            if qty == 0.0:
                OP[k-1][pos] = pos  # no material needed — dummy slot
                continue

            if pos == 0:
                # First activity: always a new independent order
                OP[k-1][pos] = pos
                slot_qty[k-1][pos] = qty
                continue

            # Responsible slot of the immediately preceding activity (i-1)
            prev_slot = OP[k-1][pos - 1]

            if slot_qty[k-1][prev_slot] + qty <= inst.S[k] + 1e-9:
                # Enough storage space — binary choice
                if random.random() < p_piggyback:
                    OP[k-1][pos] = prev_slot          # piggyback on (i-1)
                    slot_qty[k-1][prev_slot] += qty
                else:
                    OP[k-1][pos] = pos                # new independent order
                    slot_qty[k-1][pos] = qty
            else:
                # Not enough space — MUST place new order
                OP[k-1][pos] = pos
                slot_qty[k-1][pos] = qty

    return OP


def random_chromosome(inst: ProjectInstance,
                       bias_prob: float = 0.5) -> Chromosome:
    if random.random() < bias_prob:
        AL = _biased_activity_list(inst, bias=random.uniform(0.3, 0.9))
        MA = [random.choice(inst.modes[act]) for act in AL]
    else:
        AL = _random_activity_list(inst)
        MA = [random.choice(inst.modes[act]) for act in AL]
    OP = _build_order_plan_yan(AL, MA, inst, p_piggyback=0.5)
    return Chromosome(AL, MA, OP)


def _is_feasible_AL(AL: List[int], inst: ProjectInstance) -> bool:
    pos = {act: p for p, act in enumerate(AL)}
    for (i, j) in inst.E:
        if pos[i] >= pos[j]:
            return False
    return True


# =============================================================================
# 5.  PARETO ARCHIVE
# =============================================================================

class Archive:
    """Fixed-size Pareto archive with crowding-distance pruning."""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.solutions: List[Chromosome] = []

    def add(self, sol: Chromosome) -> bool:
        """Add sol if non-dominated and not duplicate. Returns True if added."""
        # Remove archive members dominated by sol
        self.solutions = [s for s in self.solutions if not sol.dominates(s)]
        # Reject if dominated or duplicate
        if any(s.dominates(sol) for s in self.solutions):
            return False
        if any(abs(s.F1 - sol.F1) < 1e-6 and abs(s.F2 - sol.F2) < 1e-6
               for s in self.solutions):
            return False
        self.solutions.append(sol.copy())
        if len(self.solutions) > self.max_size:
            self._prune()
        return True

    def _compute_crowding(self):
        sols = self.solutions
        n = len(sols)
        for s in sols:
            s.crowd = 0.0
        if n <= 2:
            for s in sols:
                s.crowd = float('inf')
            return
        for obj_fn in [lambda s: s.F1, lambda s: s.F2]:
            sorted_s = sorted(sols, key=obj_fn)
            sorted_s[0].crowd  = float('inf')
            sorted_s[-1].crowd = float('inf')
            f_range = obj_fn(sorted_s[-1]) - obj_fn(sorted_s[0])
            if f_range < 1e-9:
                continue
            for i in range(1, n - 1):
                sorted_s[i].crowd += (
                    obj_fn(sorted_s[i+1]) - obj_fn(sorted_s[i-1])
                ) / f_range

    def _prune(self):
        self._compute_crowding()
        self.solutions.sort(key=lambda s: s.crowd, reverse=True)
        self.solutions = self.solutions[:self.max_size]

    def get_leader(self) -> Optional[Chromosome]:
        """Roulette selection weighted by crowding distance."""
        if not self.solutions:
            return None
        self._compute_crowding()
        crowd = np.array([s.crowd for s in self.solutions])
        crowd = np.clip(crowd, 0, 1e6)
        total = crowd.sum()
        if total < 1e-9:
            return random.choice(self.solutions)
        probs = crowd / total
        idx = np.random.choice(len(self.solutions), p=probs)
        return self.solutions[idx]

    def pareto_front(self) -> List[Tuple[float, float]]:
        return sorted([(s.F1, s.F2) for s in self.solutions], key=lambda x: x[0])

    def best_feasible(self) -> Optional[Chromosome]:
        feasible = [s for s in self.solutions
                    if s._decoded and s._decoded.get('feasible', False)]
        if not feasible:
            return None
        return min(feasible, key=lambda s: s.F1)


# =============================================================================
# 6.  GWO POSITION UPDATE  (discrete adaptation for AL/MA/OP)
# =============================================================================

def _merge_activity_lists(
        wolf_AL: List[int],
        alpha_AL: List[int],
        beta_AL:  List[int],
        delta_AL: List[int],
        inst: ProjectInstance,
        a: float) -> List[int]:
    """
    Discrete GWO AL update.

    Each position in the new AL is filled by drawing from one of three
    sources (alpha, beta, delta).  The probability of following each
    leader increases as a → 0 (exploitation).  During high-a exploration
    the wolf's own AL is also considered (random restart mechanism).

    Specifically, for each candidate activity in the ready set:
      p_alpha = (2-a)/6,  p_beta = (2-a)/6,  p_delta = (2-a)/6
      p_wolf  = a/2  (own AL, decreases over time)
      → pick the activity that would be first scheduled in the chosen source.

    After drawing, fill remaining activities in topological order.
    """
    N    = inst.N
    succ = inst.successors
    pred = inst.predecessors

    # Position maps for each source
    pos_alpha = {act: p for p, act in enumerate(alpha_AL)}
    pos_beta  = {act: p for p, act in enumerate(beta_AL)}
    pos_delta = {act: p for p, act in enumerate(delta_AL)}
    pos_wolf  = {act: p for p, act in enumerate(wolf_AL)}

    # Weights: alpha/beta/delta each get (2-a)/6; wolf gets a/2
    w_leader = (2.0 - a) / 6.0
    w_wolf   = a / 2.0
    total_w  = 3 * w_leader + w_wolf
    p_alpha  = w_leader / total_w
    p_beta   = w_leader / total_w
    p_delta  = w_leader / total_w
    p_wolf   = w_wolf   / total_w

    in_deg = {i: len(pred[i]) for i in range(1, N + 1)}
    ready  = [i for i in range(1, N + 1) if in_deg[i] == 0]
    new_AL = []
    scheduled: Set[int] = set()

    while ready:
        # Choose which source to follow
        r = random.random()
        if r < p_alpha:
            # Pick activity in ready set that appears first in alpha_AL
            act = min(ready, key=lambda x: pos_alpha.get(x, N))
        elif r < p_alpha + p_beta:
            act = min(ready, key=lambda x: pos_beta.get(x,  N))
        elif r < p_alpha + p_beta + p_delta:
            act = min(ready, key=lambda x: pos_delta.get(x, N))
        else:
            act = min(ready, key=lambda x: pos_wolf.get(x,  N))

        ready.remove(act)
        new_AL.append(act)
        scheduled.add(act)
        for s in succ[act]:
            in_deg[s] -= 1
            if in_deg[s] == 0:
                ready.append(s)

    return new_AL


def _update_mode_assignment(
        new_AL:   List[int],
        wolf_MA:  List[int],
        alpha:    Chromosome,
        beta:     Chromosome,
        delta:    Chromosome,
        inst:     ProjectInstance,
        a:        float) -> List[int]:
    """
    For each position in new_AL, select mode from alpha/beta/delta/wolf
    with equal probability among the three leaders (1/3 each) when a is
    small (exploitation), and with increasing probability of random mode
    flip as a grows (exploration).
    """
    N = len(new_AL)
    # Build act→mode maps for each source
    alpha_mode = {act: alpha.MA[p] for p, act in enumerate(alpha.AL)}
    beta_mode  = {act: beta.MA[p]  for p, act in enumerate(beta.AL)}
    delta_mode = {act: delta.MA[p] for p, act in enumerate(delta.AL)}
    wolf_mode  = {act: wolf_MA[p]  for p, act in enumerate(new_AL)}

    new_MA = []
    p_random = a / 4.0   # exploration: random mode flip probability

    for pos in range(N):
        act = new_AL[pos]
        if random.random() < p_random:
            # Random mode (exploration)
            new_MA.append(random.choice(inst.modes[act]))
        else:
            # Draw from one of the three leaders
            r = random.random()
            if r < 1/3:
                m = alpha_mode.get(act, random.choice(inst.modes[act]))
            elif r < 2/3:
                m = beta_mode.get(act,  random.choice(inst.modes[act]))
            else:
                m = delta_mode.get(act, random.choice(inst.modes[act]))
            # Clamp to valid modes
            if m not in inst.modes[act]:
                m = random.choice(inst.modes[act])
            new_MA.append(m)

    return new_MA


def _rebuild_order_plan(
        new_AL: List[int],
        new_MA: List[int],
        inst:   ProjectInstance,
        a:      float) -> List[List[int]]:
    """
    Rebuild OP from scratch given the new AL and MA — identical to
    NSGA-II's _repair_OP() which calls _build_order_plan_yan().

    The piggybacking probability is driven by the GWO convergence
    parameter a: high a (exploration) → lower p_piggyback (more
    independent orders, diverse cost structures); low a (exploitation)
    → higher p_piggyback (more consolidation, lower ordering cost).

    This ensures F2 is properly optimised through the ordering plan
    rather than accidentally inflated by broken inheritance mappings.
    """
    # Map a ∈ [0,2] to p_piggyback ∈ [0.5, 0.8]
    # When a=2 (start): p_piggyback=0.5  (balanced exploration)
    # When a=0 (end):   p_piggyback=0.8  (strong consolidation → lower F2)
    p_piggyback = 0.5 + (2.0 - a) * 0.15
    p_piggyback = min(max(p_piggyback, 0.0), 1.0)
    return _build_order_plan_yan(new_AL, new_MA, inst,
                                            p_piggyback=p_piggyback)


def gwo_update(
        wolf:  Chromosome,
        alpha: Chromosome,
        beta:  Chromosome,
        delta: Chromosome,
        inst:  ProjectInstance,
        a:     float) -> Chromosome:
    """
    Full GWO position update for one wolf.

    AL and MA are updated via GWO blending toward the three leaders.
    OP is rebuilt from scratch given the new AL and MA — identical to
    NSGA-II's repair strategy — ensuring fair F2 comparison.
    """
    # 1. Update Activity List (GWO blending in permutation space)
    new_AL = _merge_activity_lists(
        wolf.AL, alpha.AL, beta.AL, delta.AL, inst, a)

    # 2. Update Mode Assignment (GWO blending of integer modes)
    new_MA = _update_mode_assignment(
        new_AL, wolf.MA, alpha, beta, delta, inst, a)

    # 3. Rebuild Ordering Plan from scratch — same as NSGA-II _repair_OP()
    #    This prevents OP inheritance artifacts from inflating F2
    new_OP = _rebuild_order_plan(new_AL, new_MA, inst, a)

    return Chromosome(new_AL, new_MA, new_OP)


# =============================================================================
# 7.  PERFORMANCE METRICS
# =============================================================================

def hypervolume_2d(pareto_front: List[Tuple[float,float]],
                   ref_point:    Tuple[float,float]) -> float:
    """Exact 2-D hypervolume dominated by pareto_front w.r.t. ref_point."""
    if not pareto_front:
        return 0.0
    pf = sorted(pareto_front, key=lambda x: x[0])
    hv = 0.0
    prev_f1 = pf[0][0]
    for i in range(1, len(pf)):
        hv += (pf[i][0] - prev_f1) * (ref_point[1] - pf[i-1][1])
        prev_f1 = pf[i][0]
    hv += (ref_point[0] - prev_f1) * (ref_point[1] - pf[-1][1])
    return max(hv, 0.0)


def compute_MID(pareto: List[Chromosome]) -> float:
    """Mean Ideal Distance."""
    if not pareto:
        return float('inf')
    f1_max = max(c.F1 for c in pareto) or 1.0
    f2_max = max(c.F2 for c in pareto) or 1.0
    dists = [math.sqrt((c.F1/f1_max)**2 + (c.F2/f2_max)**2) for c in pareto]
    return sum(dists) / len(dists)


def compute_SNS(pareto: List[Chromosome]) -> float:
    """Spread of Non-dominated Solutions."""
    n = len(pareto)
    if n <= 1:
        return 0.0
    f1_max = max(c.F1 for c in pareto) or 1.0
    f2_max = max(c.F2 for c in pareto) or 1.0
    dists  = [math.sqrt((c.F1/f1_max)**2 + (c.F2/f2_max)**2) for c in pareto]
    mid    = sum(dists) / n
    var    = sum((d - mid)**2 for d in dists) / max(n - 1, 1)
    return math.sqrt(var)


def spacing_metric(pareto: List[Chromosome]) -> float:
    """Spacing — uniformity of Pareto front distribution."""
    n = len(pareto)
    if n < 2:
        return 0.0
    f1_max = max(c.F1 for c in pareto) or 1.0
    f2_max = max(c.F2 for c in pareto) or 1.0
    pts = [(c.F1/f1_max, c.F2/f2_max) for c in pareto]
    dists = [
        min(abs(pts[i][0]-pts[j][0]) + abs(pts[i][1]-pts[j][1])
            for j in range(n) if j != i)
        for i in range(n)
    ]
    d_bar = sum(dists) / n
    return math.sqrt(sum((d - d_bar)**2 for d in dists) / n)


# =============================================================================
# 8.  MOGWO PARAMETERS
# =============================================================================

@dataclass
class MOGWOParams:
    n_wolves:     int = 100
    max_evals:    int = 15000   # includes initial pack and all wolf updates
    archive_size: int = 100
    seed:         int = 42


def run_mogwo(inst: ProjectInstance,
              params: MOGWOParams = MOGWOParams(),
              verbose: bool = True
              ) -> Tuple[List[Chromosome], List[Dict]]:
    """
    Run MOGWO under an exact objective-function-evaluation budget.

    Every newly decoded wolf counts as one NFE, including the initial pack.
    The GWO control parameter ``a`` decreases from 2 to 0 as a function of
    evaluation-budget progress rather than raw iteration count.
    """
    random.seed(params.seed)
    np.random.seed(params.seed)

    if params.max_evals < params.n_wolves:
        raise ValueError('max_evals must be at least n_wolves')

    archive = Archive(max_size=params.archive_size)
    history: List[Dict] = []

    if verbose:
        print('=' * 72)
        print('MOGWO — MM-RCPSMOP-LSS | fair NFE budget')
        print(f'  n_wolves={params.n_wolves}, max_evals={params.max_evals}, '
              f'archive_size={params.archive_size}')
        print('=' * 72)
        print(f"  {'Iter':>5}  {'NFE':>7}  {'|Arc|':>6}  {'F1_min':>8}  "
              f"{'F2_min':>12}  {'Time(s)':>8}")
        print('  ' + '-' * 58)

    pack: List[Chromosome] = []
    nfe = 0
    for _ in range(params.n_wolves):
        # Same ordinary chromosome generator and bias probability used for
        # NSGA-II initialization to avoid algorithm-specific seeding advantage.
        wolf = random_chromosome(inst, bias_prob=0.5)
        evaluate(wolf, inst)
        nfe += 1
        pack.append(wolf)
        archive.add(wolf)

    t0 = time.time()
    iteration = 0

    while nfe < params.max_evals:
        iteration += 1
        remaining = params.max_evals - nfe
        batch_n = min(params.n_wolves, remaining)

        progress = (nfe - params.n_wolves) / max(
            params.max_evals - params.n_wolves, 1)
        progress = min(max(progress, 0.0), 1.0)
        a = 2.0 * (1.0 - progress)

        alpha = archive.get_leader() or random.choice(pack)
        beta  = archive.get_leader() or random.choice(pack)
        delta = archive.get_leader() or random.choice(pack)

        new_pack: List[Chromosome] = []
        for wolf in pack[:batch_n]:
            new_wolf = gwo_update(wolf, alpha, beta, delta, inst, a)
            evaluate(new_wolf, inst)
            nfe += 1
            archive.add(new_wolf)
            new_pack.append(new_wolf)

        # A partial final batch is possible when max_evals is not divisible
        # by pack size.  Preserve untouched wolves only for a well-formed pack;
        # the run terminates immediately once the exact budget is reached.
        if batch_n < params.n_wolves:
            new_pack.extend(pack[batch_n:])
        pack = new_pack

        pf = archive.pareto_front()
        f1_min = min(p[0] for p in pf) if pf else float('inf')
        f2_min = min(p[1] for p in pf) if pf else float('inf')
        history.append({
            'iter': iteration, 'nfe': nfe,
            'archive_size': len(archive.solutions),
            'F1_min': f1_min, 'F2_min': f2_min, 'a': a,
        })

        if verbose and (iteration == 1 or iteration % 10 == 0 or nfe >= params.max_evals):
            elapsed = time.time() - t0
            print(f'  {iteration:>5}  {nfe:>7}  {len(archive.solutions):>6}  '
                  f'{f1_min:>8.1f}  {f2_min:>12.1f}  {elapsed:>8.1f}')

    if verbose:
        print(f'\n  Finished at exactly NFE={nfe} in {time.time()-t0:.1f}s')

    pareto_solutions = sorted(
        [s for s in archive.solutions if (s._decoded or {}).get('feasible', False)],
        key=lambda s: s.F1
    )
    return pareto_solutions, history


# =============================================================================
# 10.  PLOTS  (consistent style with NSGA-II)
# =============================================================================

_CMAP_JOBS  = plt.cm.tab20.colors
_MAT_COLORS = ['#1f77b4','#d62728','#2ca02c','#ff7f0e',
               '#9467bd','#8c564b','#e377c2','#7f7f7f']


def plot_pareto(pareto: List[Chromosome],
                path: str = "mogwo_pareto.png"):
    F1s = [c.F1 for c in pareto]
    F2s = [c.F2 for c in pareto]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(F1s, F2s, 's-', color='darkorange', lw=2, ms=8)
    for f1, f2 in zip(F1s, F2s):
        ax.annotate(f'({f1:.0f},{f2:.0f})', (f1, f2),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Makespan  $F^1$", fontsize=12)
    ax.set_ylabel("Total Cost  $F^2$", fontsize=12)
    ax.set_title("MOGWO Pareto Frontier  —  MM-RCPSMOP-SSC", fontsize=12)
    ax.grid(True, ls='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Pareto plot      → {path}")


def plot_convergence(history: List[Dict],
                     path: str = "mogwo_convergence.png"):
    iters = [h['iter']   for h in history]
    f1min = [h['F1_min'] for h in history]
    f2min = [h['F2_min'] for h in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(iters, f1min, color='darkorange', lw=1.5)
    ax1.set_ylabel("Min Makespan $F^1$", fontsize=10)
    ax1.set_title("MOGWO Convergence", fontsize=11, fontweight='bold')
    ax1.grid(True, ls='--', alpha=0.4)

    ax2.plot(iters, f2min, color='steelblue', lw=1.5)
    ax2.set_ylabel("Min Cost $F^2$", fontsize=10)
    ax2.set_xlabel("Iteration", fontsize=10)
    ax2.grid(True, ls='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Convergence plot → {path}")


def _compute_renewable_utilisation(sol: Dict,
                                    inst: ProjectInstance) -> Dict[int, List[float]]:
    T    = inst.T
    N    = inst.N
    util = {j: [0.0] * (T + 1) for j in range(1, inst.JR + 1)}
    for i in range(1, N + 1):
        if i not in sol['start']:
            continue
        m   = sol['mode'][i]
        st  = sol['start'][i]
        dur = inst.d[i, m]
        for t in range(st, min(st + dur, T + 1)):
            for j in range(1, inst.JR + 1):
                util[j][t] += inst.req_R.get((i, j, m), 0)
    return util


def plot_solution_dashboard(sol:  Dict,
                             inst: ProjectInstance,
                             title_suffix: str = "",
                             path: str = "mogwo_dashboard.png"):
    """Four-row dashboard: Gantt, renewable utilisation, inventory, cumulative NR consumption."""
    N        = inst.N
    T        = inst.T
    makespan = int(sol['F1'])
    acts     = list(range(2, N))
    times    = list(range(0, T + 1))
    x_max    = makespan + max(6, int(makespan * 0.12))

    n_acts  = len(acts)
    gantt_h = max(6.0, n_acts * 0.28)
    total_h = gantt_h + 6.5

    fig = plt.figure(figsize=(18, total_h), constrained_layout=False)
    fig.suptitle(
        f"MOGWO  —  Solution Dashboard"
        + (f"  |  {title_suffix}" if title_suffix else "")
        + f"\nMakespan = {makespan},   F2 = {sol['F2']:.1f}",
        fontsize=13, fontweight='bold', y=0.99
    )
    gs = fig.add_gridspec(4, 1,
                          height_ratios=[gantt_h / total_h, 0.14, 0.18, 0.18],
                          hspace=0.44, left=0.08, right=0.97,
                          top=0.93, bottom=0.05)
    ax_gantt = fig.add_subplot(gs[0])
    ax_renew = fig.add_subplot(gs[1], sharex=ax_gantt)
    ax_inv   = fig.add_subplot(gs[2], sharex=ax_gantt)
    ax_cum   = fig.add_subplot(gs[3], sharex=ax_gantt)

    # ── (a) Gantt ─────────────────────────────────────────────────────────────
    label_offset = max(x_max * 0.003, 0.25)

    for i in acts:
        m   = sol['mode'][i]
        st  = sol['start'][i]
        dur = inst.d[i, m]
        col = _CMAP_JOBS[(i - 2) % len(_CMAP_JOBS)]
        ax_gantt.barh(i, dur, left=st, height=0.65,
                      color=col, edgecolor='white', lw=0.4, zorder=3)
        label   = f"J{i},m{m}"
        bar_end = st + dur
        if dur == 0:
            ax_gantt.plot(st, i, 'D', color=col,
                          ms=5, markeredgecolor='black',
                          markeredgewidth=0.5, zorder=4)
        ax_gantt.text(bar_end + label_offset, i, label,
                      ha='left', va='center',
                      fontsize=6.5, color='black',
                      zorder=4, clip_on=True)

    ax_gantt.set_ylabel("Job", fontsize=10)
    ax_gantt.set_title("(a)  Gantt Chart", fontsize=11, loc='left', fontweight='bold')
    ax_gantt.set_yticks(acts)
    ax_gantt.set_yticklabels([f"J{i}" for i in acts], fontsize=8)
    ax_gantt.invert_yaxis()
    ax_gantt.axvline(makespan, color='black', lw=1.5, ls='--',
                     label=f'Makespan={makespan}', zorder=5)
    ax_gantt.legend(fontsize=8, loc='lower right')
    ax_gantt.grid(True, axis='x', ls='--', alpha=0.35, zorder=1)

    # ── (b) Renewable utilisation ─────────────────────────────────────────────
    util = _compute_renewable_utilisation(sol, inst)
    renew_colors = ['#1f77b4','#d62728','#2ca02c','#ff7f0e','#9467bd','#8c564b']
    for j in range(1, inst.JR + 1):
        col   = renew_colors[(j-1) % len(renew_colors)]
        usage = util[j]
        ax_renew.step(times, usage, where='post', color=col, lw=1.8,
                      label=f'R{j} usage', zorder=3)
        ax_renew.fill_between(times, usage, step='post', color=col, alpha=0.20)
        ax_renew.axhline(inst.R_R[j], color=col, ls='--', lw=1.2,
                          label=f'R{j} cap={inst.R_R[j]}')

    ax_renew.set_ylabel("Units", fontsize=10)
    ax_renew.set_title("(b)  Renewable Resource Utilisation",
                       fontsize=11, loc='left', fontweight='bold')
    ax_renew.legend(fontsize=8, loc='upper right', ncol=min(inst.JR*2, 4))
    ax_renew.grid(True, ls='--', alpha=0.35)
    ax_renew.set_ylim(bottom=0)

    # ── (c) On-hand material inventory ───────────────────────────────────────
    if sol.get('inventory'):
        for k in range(1, inst.K + 1):
            col = _MAT_COLORS[(k-1) % len(_MAT_COLORS)]
            inv = [sol['inventory'].get((k, t), 0.0) for t in times]
            ax_inv.step(times, inv, where='post', color=col, lw=2.0,
                        label=f'N{k} inventory', zorder=3)
            ax_inv.fill_between(times, inv, step='post', color=col, alpha=0.12)
            ax_inv.axhline(inst.S[k], color=col, ls='--', lw=1.0, alpha=0.8,
                            label=f'N{k} storage cap={inst.S[k]:.0f}')

    ax_inv.set_ylabel("Quantity", fontsize=10)
    ax_inv.set_title("(c)  On-hand Material Inventory  (storage space constraint)",
                     fontsize=11, loc='left', fontweight='bold')
    ax_inv.legend(fontsize=7.5, loc='upper right',
                  ncol=min(inst.K*2, 6), framealpha=0.85)
    ax_inv.grid(True, ls='--', alpha=0.35)
    ax_inv.set_ylim(bottom=0)

    # ── (d) Cumulative nonrenewable consumption ───────────────────────────────
    # Import the helper from the NSGA-II companion or redefine inline
    cum_colors = ['#1f77b4','#d62728','#2ca02c','#ff7f0e','#9467bd','#8c564b']
    cum: Dict[int, List[float]] = {k: [0.0]*(T+1) for k in range(1, inst.K+1)}
    for i in range(1, N+1):
        if i not in sol['start']:
            continue
        m_i  = sol['mode'][i]
        st_i = sol['start'][i]
        dur_i = inst.d[i, m_i]
        if dur_i == 0:
            continue
        for k in range(1, inst.K+1):
            req = inst.r.get((i, k, m_i), 0.0)
            if req == 0.0:
                continue
            rate = req / dur_i
            for t in range(T+1):
                cum[k][t] += rate * max(0, min(t - st_i + 1, dur_i))

    for k in range(1, inst.K + 1):
        col    = cum_colors[(k-1) % len(cum_colors)]
        budget = inst.R_NR[k]
        ax_cum.plot(times, cum[k], color=col, lw=2.0,
                    label=f'N{k} consumed', zorder=3)
        ax_cum.fill_between(times, cum[k], color=col, alpha=0.10, zorder=2)
        ax_cum.axhline(budget, color=col, ls='--', lw=1.2, alpha=0.85,
                        label=f'N{k} budget R={budget}', zorder=4)
        final_val = cum[k][min(makespan, T)]
        pct_used  = 100.0 * final_val / budget if budget > 0 else 0.0
        ax_cum.annotate(
            f'{final_val:.1f} ({pct_used:.0f}%)',
            xy=(makespan, final_val),
            xytext=(makespan + x_max * 0.01, final_val),
            fontsize=7.5, color=col, va='center',
            arrowprops=dict(arrowstyle='->', color=col, lw=0.8),
        )

    ax_cum.set_ylabel("Cumulative qty", fontsize=10)
    ax_cum.set_xlabel("Time  $t$", fontsize=10)
    ax_cum.set_title(
        "(d)  Cumulative Nonrenewable Material Consumption  "
        "(vs global budget R\u2096 — constraint C12)",
        fontsize=11, loc='left', fontweight='bold')
    ax_cum.legend(fontsize=7.5, loc='upper left',
                  ncol=min(inst.K*2, 6), framealpha=0.85)
    ax_cum.grid(True, ls='--', alpha=0.35)
    ax_cum.set_ylim(bottom=0)

    for ax in (ax_gantt, ax_renew, ax_inv, ax_cum):
        ax.set_xlim(0, x_max)
        ax.tick_params(axis='x', labelsize=8)
        ax.tick_params(axis='y', labelsize=8)
    plt.setp(ax_gantt.get_xticklabels(), visible=False)
    plt.setp(ax_renew.get_xticklabels(), visible=False)
    plt.setp(ax_inv.get_xticklabels(),   visible=False)

    plt.savefig(path, dpi=160, bbox_inches='tight')
    plt.close()
    print(f"  Solution dashboard → {path}")


# =============================================================================
# 11.  MAIN
# =============================================================================

if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    mm_file  = os.path.join(BASE_DIR, "Allprobs", "j3047_4.mm")
    if not os.path.exists(mm_file):
        candidates = [
            os.path.join(BASE_DIR, "j3047_4.mm"),
        ]
        for c in candidates:
            if os.path.exists(c):
                mm_file = c
                break

    print(f"Instance file : {mm_file}\n")

    inst = parse_mm_file(
        filepath = mm_file,
        CI       = 20.0,
        OC_mat   = {1: 100.0, 2: 100.0, 3: 100.0},
        IC_mat   = {1: 2.0,   2: 2.0,   3: 2.0  },
    )

    print("Instance summary")
    print(f"  Jobs (incl. dummies)  : {inst.N}")
    print(f"  Renewable resources   : {inst.JR}  (NOT materials)")
    print(f"  Materials (= NR res.) : {inst.K}")
    print(f"  Planning horizon T    : {inst.T}")
    print(f"  Precedence arcs       : {len(inst.E)}")
    print()
    print(f"  {'Mat':>4}  {'Budget':>8}  {'Storage':>9}  {'OC':>6}  {'IC':>6}")
    print("  " + "-" * 40)
    for k in range(1, inst.K + 1):
        print(f"  {k:>4}  {inst.R_NR[k]:>8}  "
              f"{inst.S[k]:>9.1f}  {inst.OC[k]:>6.1f}  {inst.IC[k]:>6.1f}")

    params = MOGWOParams(
        n_wolves     = 100,
        max_evals    = 15000,
        archive_size = 100,
        seed         = 42,
    )

    pareto, history = run_mogwo(inst, params, verbose=True)

    mid = compute_MID(pareto)
    sns = compute_SNS(pareto)
    sp  = spacing_metric(pareto)
    print(f"\n  Pareto front size : {len(pareto)}")
    print(f"  MID               : {mid:.4f}  (lower = better quality)")
    print(f"  SNS               : {sns:.4f}  (higher = better diversity)")
    print(f"  Spacing           : {sp:.4f}   (lower = more uniform)")

    print("\n" + "=" * 55)
    print("  PARETO FRONTIER")
    print("=" * 55)
    print(f"  {'#':>3}  {'Makespan F1':>12}  {'Total Cost F2':>14}")
    print("  " + "-" * 34)
    for idx, c in enumerate(pareto):
        print(f"  {idx+1:>3}  {c.F1:>12.1f}  {c.F2:>14.1f}")

    print("\n  Generating plots ...")
    plot_pareto(pareto)
    plot_convergence(history)

    for idx, c in enumerate(pareto):
        sol = c._decoded
        if sol is None:
            evaluate(c, inst)
            sol = c._decoded
        sol['F2'] = c.F2
        plot_solution_dashboard(
            sol, inst,
            title_suffix = f"F1={c.F1:.0f}, F2={c.F2:.0f}",
            path         = f"mogwo_dashboard_F1_{int(c.F1):04d}.png",
        )

    print("\nDone.")
