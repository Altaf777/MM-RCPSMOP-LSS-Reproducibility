"""
=============================================================================
NSGA-II  for  MM-RCPSMOP-LSS — fair-budget revision
Multi-Mode Resource-Constrained Project Scheduling and Material Ordering
Problem with Storage Space Constraints
=============================================================================
Based on:
  Zhang & Cui (2021) "Project scheduling and material ordering problem
  with storage space constraints", Automation in Construction 129, 103796.

ENCODING  (extended from Yan / Zhang & Cui)
--------------------------------------------
Each individual is a  (2 + K) × N  matrix  where N = number of activities
(including dummy source and sink):

  Row 0  : AL  – Activity List
            A permutation of activity indices 1..N giving the priority
            order in which activities enter the scheduling process.
            AL[pos] = i  means activity i has scheduling priority pos.

  Row 1  : MA  – Mode Assignment   ← NEW (not in Zhang & Cui base paper)
            MA[pos] = m  means the activity at position pos executes in
            mode m (1-based).

  Rows 2..K+1 : OP_k – Ordering Plan for material k  (k = 1..K)
            OP_k[pos] = j  means the material k required by the activity
            at position pos is ordered together with (i.e., at the same
            time as) the activity at position j in the activity list.
            Specifically OP_k[pos] <= pos  (order at most as late as
            the activity's own start position, so materials arrive on time).
            If OP_k[pos] = pos  → a new individual order is placed.
            If OP_k[pos] = j < pos → piggybacked on activity j's order.

DECODING  (Schedule Generation Scheme, SGS)
-------------------------------------------
Iterates through the AL in order.  For each activity i (at position pos):
  1. Mode  m  is read from MA[pos].
  2. Earliest feasible start time  t*  is the maximum of:
       - finish time of all predecessors,
       - times when all materials for (i, m) are on-site (= ordering
         time of the responsible order for each material k),
       - earliest time when renewable resource constraints are satisfied
         for d[i,m] consecutive periods starting at t*.
  3. The ordering time for material k is determined by OP_k:
       if OP_k[pos] == pos  →  new order placed AT t*  (or earlier if
                                storage constraint forces it later)
       if OP_k[pos] == j    →  material k is received with activity j's
                                order, which was placed at activity j's
                                start time.
  4. Before placing an order, check that the storage space constraint
     is satisfied at the ordering time.  If not, delay the order (and
     therefore the activity) until space is available.

OBJECTIVES
----------
  F1 = makespan  = start time of dummy supersink
  F2 = total cost = inventory cost + ordering cost + indirect cost

CONVENTIONS (consistent with PSPLIB and the Gurobi model)
----------------------------------------------------------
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
# ── Re-use the ProjectInstance and parse_mm_file from the Gurobi module ──────
# If you run this file standalone, it imports from the same directory.
# Alternatively, the classes are duplicated below for self-containment.

# =============================================================================
# 0.  PROJECT INSTANCE  (identical to the Gurobi model — shared definition)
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

    # ── Derived helpers ───────────────────────────────────────────────────────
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
# 1.  PSPLIB .mm PARSER  (identical to Gurobi module)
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
# 2.  CHROMOSOME  REPRESENTATION
# =============================================================================

class Chromosome:
    """
    (2 + K) × N  matrix  (stored as three Python lists for clarity):

      AL  : list of length N  – activity list (permutation of 1..N)
      MA  : list of length N  – mode assignment (MA[pos] = mode of AL[pos])
      OP  : list of K lists, each of length N
            OP[k-1][pos] = position j  (0-based position index in AL)
            meaning: material k for the activity at position pos is
            ordered together with the activity at position j.
            j <= pos  always  (order cannot be placed after activity starts).

    All indices are stored in 0-based position space internally;
    activity IDs (1-based) are stored in AL.
    """
    __slots__ = ('AL', 'MA', 'OP', 'F1', 'F2',
                 'rank', 'crowd', '_decoded')

    def __init__(self, AL: List[int], MA: List[int],
                 OP: List[List[int]]):
        self.AL  = AL          # positions 0..N-1, values = activity IDs 1..N
        self.MA  = MA          # positions 0..N-1, values = mode 1..M_i
        self.OP  = OP          # K lists, each length N, values = position 0..pos
        self.F1: float = float('inf')
        self.F2: float = float('inf')
        self.rank:  int   = 0
        self.crowd: float = 0.0
        self._decoded: Optional[Dict] = None   # cached SGS result

    def copy(self) -> 'Chromosome':
        c = Chromosome(
            self.AL[:],
            self.MA[:],
            [op[:] for op in self.OP]
        )
        c.F1 = self.F1; c.F2 = self.F2
        c.rank = self.rank; c.crowd = self.crowd
        c._decoded = copy.deepcopy(self._decoded)
        return c


# =============================================================================
# 3.  SGS  –  SCHEDULE GENERATION SCHEME  (DECODER)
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


# =============================================================================
# 4.  CHROMOSOME INITIALISATION
# =============================================================================

def _random_activity_list(inst: ProjectInstance) -> List[int]:
    """
    Generate a random feasible activity list (topological order).
    Uses the randomised version of Hartmann (1998):
      Maintain a 'ready set' of activities whose predecessors are all scheduled.
      At each step pick one at random from the ready set.
    """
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
    """
    Compute latest finish time (LFT) for each activity using backward pass
    with minimum-duration modes.  Activities with small float (LFT - EFT)
    are on or near the critical path and should be scheduled early.
    """
    N    = inst.N
    pred = inst.predecessors
    succ = inst.successors

    # Forward pass: earliest finish time with min durations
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

    # Backward pass: latest start time
    lst: Dict[int, int] = {N: makespan_lb}
    for act in reversed(order):
        if act == N:
            lst[act] = makespan_lb
        lft_act = min(
            (lst[s] for s in succ[act]),
            default=makespan_lb
        )
        min_dur = min(inst.d[act, m] for m in inst.modes[act])
        lst[act] = lft_act - min_dur

    # Float = lst - est; smaller float → higher priority
    float_val: Dict[int, int] = {}
    for act in order:
        est = max((eft[p] for p in pred[act]), default=0)
        float_val[act] = lst[act] - est

    return float_val


def _biased_activity_list(inst: ProjectInstance,
                          bias: float = 0.5) -> List[int]:
    """
    Generate a feasible activity list biased toward scheduling
    low-float (critical-path) activities early.

    With probability `bias`, choose the activity with lowest float
    from the ready set.  Otherwise choose randomly (pure random).
    This creates diversity while still exploring short-makespan solutions.
    """
    N          = inst.N
    pred       = inst.predecessors
    succ       = inst.successors
    float_val  = _latest_finish_times(inst)

    in_deg = {i: len(pred[i]) for i in range(1, N + 1)}
    ready  = [i for i in range(1, N + 1) if in_deg[i] == 0]
    AL     = []

    while ready:
        if random.random() < bias:
            # Pick activity with minimum float (most critical first)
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


def _low_r1_mode_assignment(AL: List[int],
                             inst: ProjectInstance) -> List[int]:
    """
    Assign modes preferring the mode with lowest renewable resource
    consumption (to reduce R1 bottleneck and allow more parallelism).
    With 50% probability use the lowest-R1 mode, else random.
    """
    MA = []
    for act in AL:
        modes = inst.modes[act]
        if len(modes) == 1:
            MA.append(modes[0])
        elif random.random() < 0.5:
            # Pick mode with lowest total R1 usage (r1 * dur)
            best_m = min(modes,
                         key=lambda m: sum(
                             inst.req_R.get((act, j, m), 0) * inst.d[act, m]
                             for j in range(1, inst.JR + 1)
                         ))
            MA.append(best_m)
        else:
            MA.append(random.choice(modes))
    return MA


def _random_mode_assignment(AL: List[int],
                             inst: ProjectInstance) -> List[int]:
    """Assign a random feasible mode to each activity."""
    MA = []
    for act in AL:
        MA.append(random.choice(inst.modes[act]))
    return MA


def _build_order_plan_yan(
        AL: List[int], MA: List[int],
        inst: ProjectInstance,
        p_piggyback: float = 0.5) -> List[List[int]]:
    """
    Yan et al. OP generation procedure.

    For the i-th activity (pos) in the AL and material k:
      - Identify the responsible order slot of the (i-1)-th activity.
      - If adding qty to that slot keeps the total <= S[k]:
            with prob p_piggyback -> piggyback on (i-1)\'s slot
            with prob 1-p_piggyback -> place a new independent order
      - If adding qty would exceed S[k]:
            MUST place a new independent order.

    Only the immediately preceding activity (pos-1) is ever the
    piggyback candidate -- not any arbitrary earlier slot.
    """
    N = len(AL)
    K = inst.K
    OP = [[-1] * N for _ in range(K)]

    # slot_qty[k-1][pos] = total material k quantity committed to pos\'s order
    slot_qty = [[0.0] * N for _ in range(K)]

    for pos in range(N):
        act = AL[pos]
        m   = MA[pos]

        for k in range(1, K + 1):
            qty = inst.r.get((act, k, m), 0.0)

            if qty == 0.0:
                OP[k-1][pos] = pos  # no material needed -- dummy slot
                continue

            if pos == 0:
                # First activity: always a new independent order
                OP[k-1][pos] = pos
                slot_qty[k-1][pos] = qty
                continue

            # Responsible slot of the immediately preceding activity (i-1)
            prev_slot = OP[k-1][pos - 1]

            if slot_qty[k-1][prev_slot] + qty <= inst.S[k] + 1e-9:
                # Enough storage space -- binary choice
                if random.random() < p_piggyback:
                    OP[k-1][pos] = prev_slot          # piggyback on (i-1)
                    slot_qty[k-1][prev_slot] += qty
                else:
                    OP[k-1][pos] = pos                # new independent order
                    slot_qty[k-1][pos] = qty
            else:
                # Not enough space -- MUST place new order
                OP[k-1][pos] = pos
                slot_qty[k-1][pos] = qty

    return OP


def random_chromosome(inst: ProjectInstance,
                      bias_prob: float = 0.5) -> Chromosome:
    """
    Generate a random chromosome.
    With probability bias_prob, use a biased AL (critical-path priority)
    and low-R1 mode assignment to improve diversity toward short makespans.
    Otherwise fully random.
    """
    if random.random() < bias_prob:
        AL = _biased_activity_list(inst, bias=random.uniform(0.3, 0.9))
        MA = _low_r1_mode_assignment(AL, inst)
    else:
        AL = _random_activity_list(inst)
        MA = _random_mode_assignment(AL, inst)
    OP = _build_order_plan_yan(AL, MA, inst, p_piggyback=0.5)
    return Chromosome(AL, MA, OP)


# =============================================================================
# 5.  GENETIC OPERATORS
# =============================================================================

# ── 5a.  Crossover  (two-point on AL; MA and OP inherit from parent alignment)

def crossover(p1: Chromosome, p2: Chromosome,
              inst: ProjectInstance) -> Tuple[Chromosome, Chromosome]:
    """
    Two-point order crossover on the Activity List (AL), following
    Zhang & Cui (2021) Section 3.2.2.

    Steps:
      1. Choose two random cut points on AL (excluding dummy positions 0 and N-1).
      2. For each child:
         - Copy the segment between cut points from parent 1 (or 2).
         - Fill remaining positions in the order they appear in parent 2 (or 1).
      3. For MA and OP:
         - Each activity retains its mode and order-plan entry from whichever
           parent supplied it in the child's AL.
    """
    N  = len(p1.AL)
    K  = inst.K

    # Exclude first and last (dummy source/sink)
    cut_pool = list(range(1, N - 1))
    if len(cut_pool) < 2:
        return p1.copy(), p2.copy()

    c1, c2 = sorted(random.sample(cut_pool, 2))

    def _ox(par_a: Chromosome, par_b: Chromosome) -> Chromosome:
        """One child: segment from par_a, fill from par_b."""
        segment   = par_a.AL[c1:c2]
        seg_set   = set(segment)
        remainder = [x for x in par_b.AL if x not in seg_set]

        new_AL = remainder[:c1] + segment + remainder[c1:]

        # Build act→pos map for par_a and par_b
        pos_a = {act: pos for pos, act in enumerate(par_a.AL)}
        pos_b = {act: pos for pos, act in enumerate(par_b.AL)}

        # Mode: from par_a if in segment, else from par_b
        new_MA = []
        for pos, act in enumerate(new_AL):
            if act in seg_set:
                new_MA.append(par_a.MA[pos_a[act]])
            else:
                new_MA.append(par_b.MA[pos_b[act]])

        # OP: for each material k and each new position pos,
        # the responsible position is adapted from whichever parent
        # provided the activity at this new position.
        new_OP = [[-1] * N for _ in range(K)]
        act_to_new_pos = {act: pos for pos, act in enumerate(new_AL)}

        for pos, act in enumerate(new_AL):
            src_par  = par_a if act in seg_set else par_b
            src_pos  = pos_a[act] if act in seg_set else pos_b[act]
            src_AL   = src_par.AL

            for k in range(K):
                resp_src_pos = src_par.OP[k][src_pos]
                resp_act     = src_AL[resp_src_pos]
                # Map responsible activity to new position
                if resp_act in act_to_new_pos:
                    resp_new_pos = act_to_new_pos[resp_act]
                    # Ensure resp_new_pos <= pos (ordering constraint)
                    if resp_new_pos <= pos:
                        new_OP[k][pos] = resp_new_pos
                    else:
                        # Responsible activity comes later → place new order
                        new_OP[k][pos] = pos
                else:
                    new_OP[k][pos] = pos

        # Verify feasibility of AL (topological order)
        child = Chromosome(new_AL, new_MA, new_OP)
        if not _is_feasible_AL(new_AL, inst):
            return par_a.copy()    # fall back to parent if infeasible
        return child

    return _ox(p1, p2), _ox(p2, p1)


def _is_feasible_AL(AL: List[int], inst: ProjectInstance) -> bool:
    """Check that AL respects all precedence constraints."""
    pos = {act: p for p, act in enumerate(AL)}
    for (i, j) in inst.E:
        if pos[i] >= pos[j]:
            return False
    return True


# ── 5b.  Mutation  (swap and insertion on AL; random mode flip; OP repair)

def mutate(chrom: Chromosome, inst: ProjectInstance,
           pm: float, p_mode: float = 0.30) -> Chromosome:
    """
    Apply two independent mutation mechanisms.

    1) Activity-list mutation is attempted with probability ``pm`` using
       swap or insertion.  The changed activity list is accepted only if
       all precedence relations remain feasible; otherwise the original
       activity list is retained.
    2) Independently, mode mutation is attempted with probability
       ``p_mode``.  When an activity has multiple modes, the new mode is
       drawn from the alternatives excluding its current mode.

    The ordering plan is rebuilt whenever AL or MA changes.  This makes
    mode exploration independent of whether an AL mutation is accepted.
    """
    c = chrom.copy()
    N = len(c.AL)
    pool = list(range(1, N - 1))   # non-dummy positions
    changed = False

    # ---- Activity-list mutation -----------------------------------------
    if len(pool) >= 2 and random.random() <= pm:
        cand = c.copy()
        op_choice = random.choice(['swap', 'insert'])

        if op_choice == 'swap':
            i, j = random.sample(pool, 2)
            cand.AL[i], cand.AL[j] = cand.AL[j], cand.AL[i]
            cand.MA[i], cand.MA[j] = cand.MA[j], cand.MA[i]
        else:
            i = random.choice(pool)
            act = cand.AL.pop(i)
            mode = cand.MA.pop(i)
            j = random.randint(1, N - 2)
            cand.AL.insert(j, act)
            cand.MA.insert(j, mode)

        if _is_feasible_AL(cand.AL, inst):
            c = cand
            changed = True

    # ---- Independent mode mutation -------------------------------------
    if pool and random.random() < p_mode:
        pos = random.choice(pool)
        act = c.AL[pos]
        current_mode = c.MA[pos]
        alternatives = [m for m in inst.modes[act] if m != current_mode]
        if alternatives:
            c.MA[pos] = random.choice(alternatives)
            changed = True

    if changed:
        c.OP = _repair_OP(c.AL, c.MA, c.OP, inst)

    return c

def _repair_OP(AL: List[int], MA: List[int],
               old_OP: List[List[int]],
               inst: ProjectInstance) -> List[List[int]]:
    """
    After AL is shuffled by crossover or mutation, rebuild OP using
    the same storage-aware construction as random_chromosome.
    Old OP is discarded; rebuilding from scratch is simpler and safe.
    """
    return _build_order_plan_yan(AL, MA, inst, p_piggyback=0.5)

# =============================================================================
# 6.  NSGA-II  CORE
# =============================================================================

# ── 6a.  Fast non-dominated sorting

def fast_non_dominated_sort(
        pop: List[Chromosome]) -> List[List[Chromosome]]:
    """
    Returns a list of Pareto fronts (each front is a list of Chromosomes).
    Deb et al. (2002) Algorithm 1.
    """
    n     = len(pop)
    dom_count   = [0]  * n   # number of solutions dominating i
    dom_set     = [[] for _ in range(n)]  # solutions dominated by i
    fronts: List[List[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(pop[i], pop[j]):
                dom_set[i].append(j)
            elif _dominates(pop[j], pop[i]):
                dom_count[i] += 1
        if dom_count[i] == 0:
            pop[i].rank = 1
            fronts[0].append(i)

    front_idx = 0
    while fronts[front_idx]:
        next_front: List[int] = []
        for i in fronts[front_idx]:
            for j in dom_set[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    pop[j].rank = front_idx + 2
                    next_front.append(j)
        fronts.append(next_front)
        front_idx += 1

    return [[pop[i] for i in f] for f in fronts if f]


def _constraint_violation(c: Chromosome) -> float:
    d = c._decoded or {}
    if d.get('feasible', True):
        return 0.0
    return (
        1_000_000.0 * float(d.get('n_storage_violations', 0))
        + 100_000.0 * float(d.get('nr_violations', 0))
        + 1_000.0 * float(d.get('nr_excess', 0.0))
        + 10_000.0 * float(d.get('horizon_violations', 0))
        + 100.0 * float(d.get('horizon_excess', 0.0))
    )


def _dominates(a: Chromosome, b: Chromosome) -> bool:
    """Deb-style constraint dominance followed by Pareto dominance."""
    fa = bool((a._decoded or {}).get('feasible', True))
    fb = bool((b._decoded or {}).get('feasible', True))
    if fa and not fb:
        return True
    if not fa and fb:
        return False
    if not fa and not fb:
        va, vb = _constraint_violation(a), _constraint_violation(b)
        return va < vb - 1e-12
    return (a.F1 <= b.F1 and a.F2 <= b.F2 and
            (a.F1 < b.F1 or a.F2 < b.F2))


# ── 6b.  Crowding distance

def crowding_distance(front: List[Chromosome]) -> None:
    """Assign crowding distances to a single Pareto front."""
    n = len(front)
    if n == 0:
        return
    for c in front:
        c.crowd = 0.0
    if n == 1:
        front[0].crowd = float('inf')
        return
    if n == 2:
        front[0].crowd = float('inf')
        front[1].crowd = float('inf')
        return

    for obj_fn in ('F1', 'F2'):
        sorted_f = sorted(front, key=lambda c: getattr(c, obj_fn))
        sorted_f[0].crowd  = float('inf')
        sorted_f[-1].crowd = float('inf')
        f_min = getattr(sorted_f[0],  obj_fn)
        f_max = getattr(sorted_f[-1], obj_fn)
        span  = f_max - f_min if f_max > f_min else 1e-9
        for i in range(1, n - 1):
            d = (getattr(sorted_f[i+1], obj_fn) -
                 getattr(sorted_f[i-1], obj_fn)) / span
            sorted_f[i].crowd += d


# ── 6c.  Tournament selection (binary, crowded comparison)

def _crowded_better(a: Chromosome, b: Chromosome) -> Chromosome:
    if a.rank < b.rank:
        return a
    if b.rank < a.rank:
        return b
    return a if a.crowd >= b.crowd else b


def tournament_selection(pop: List[Chromosome],
                          n_select: int) -> List[Chromosome]:
    """
    Binary tournament selection using crowded comparison operator.
    Returns n_select parents.
    """
    selected = []
    pop_size = len(pop)
    for _ in range(n_select):
        a = pop[random.randint(0, pop_size - 1)]
        b = pop[random.randint(0, pop_size - 1)]
        selected.append(_crowded_better(a, b).copy())
    return selected


# ── 6d.  Evaluate a chromosome

def evaluate(chrom: Chromosome, inst: ProjectInstance) -> None:
    """Decode and assign F1, F2 to chromosome in-place."""
    result    = decode(chrom, inst)
    chrom.F1  = result['F1']
    chrom.F2  = result['F2']
    chrom._decoded = result


# =============================================================================
# 7.  NSGA-II  MAIN LOOP
# =============================================================================

@dataclass
class NSGAIIParams:
    pop_size:    int   = 100
    max_evals:   int   = 15000   # includes initial population and offspring
    p_cross:     float = 0.9
    p_mut:       float = 0.4     # initial AL-mutation probability
    p_mut_decay: float = 0.99    # fixed decay coefficient
    p_mode:      float = 0.30    # independent mode-mutation probability
    seed:        int   = 42


def run_nsga2(inst: ProjectInstance,
              params: NSGAIIParams = NSGAIIParams(),
              verbose: bool = True
              ) -> Tuple[List[Chromosome], List[Dict]]:
    """
    Run NSGA-II under an exact objective-function-evaluation budget.

    Every call to ``evaluate`` counts as one NFE.  The initial population
    is included in the budget.  The former problem-size-dependent exhaustive
    elite-seeding stage is intentionally disabled so that computational
    effort is comparable with MOGWO.

    Returns
    -------
    pareto_front : final rank-1 solutions
    history      : records including generation and cumulative NFE
    """
    random.seed(params.seed)
    np.random.seed(params.seed)

    pop_size = params.pop_size
    if params.max_evals < pop_size:
        raise ValueError('max_evals must be at least pop_size')

    if verbose:
        print('=' * 72)
        print('NSGA-II — MM-RCPSMOP-LSS | fair NFE budget')
        print(f'  pop_size={pop_size}, max_evals={params.max_evals}, '
              f'p_cross={params.p_cross}, p_mut={params.p_mut}, '
              f'p_mode={params.p_mode}')
        print('=' * 72)
        print(f"  {'Gen':>5}  {'NFE':>7}  {'|PF|':>6}  {'F1_min':>8}  "
              f"{'F2_min':>12}  {'Time(s)':>8}")
        print('  ' + '-' * 58)

    # Ordinary, common initialization only; no exhaustive elite-seeding.
    pop: List[Chromosome] = []
    nfe = 0
    for _ in range(pop_size):
        c = random_chromosome(inst, bias_prob=0.5)
        evaluate(c, inst)
        nfe += 1
        pop.append(c)

    fronts = fast_non_dominated_sort(pop)
    for f in fronts:
        crowding_distance(f)

    history: List[Dict] = []
    t0 = time.time()
    gen = 0

    while nfe < params.max_evals:
        gen += 1
        remaining = params.max_evals - nfe
        batch_n = min(pop_size, remaining)

        # Mutation decay is tied to fraction of the evaluation budget used,
        # not raw generation count, so population-size treatments are not
        # confounded by different numbers of generations.  The exponent 100
        # preserves the original 100-generation decay scale at full budget.
        progress = (nfe - pop_size) / max(params.max_evals - pop_size, 1)
        progress = min(max(progress, 0.0), 1.0)
        pm = params.p_mut * (params.p_mut_decay ** (100.0 * progress))

        parents = tournament_selection(pop, pop_size)
        offspring: List[Chromosome] = []
        random.shuffle(parents)
        for i in range(0, pop_size - 1, 2):
            p1, p2 = parents[i], parents[i + 1]
            if random.random() < params.p_cross:
                c1, c2 = crossover(p1, p2, inst)
            else:
                c1, c2 = p1.copy(), p2.copy()
            offspring.extend([c1, c2])
        if len(offspring) < pop_size:
            offspring.append(parents[-1].copy())

        offspring = [
            mutate(c, inst, pm, params.p_mode)
            for c in offspring[:batch_n]
        ]
        for c in offspring:
            evaluate(c, inst)
            nfe += 1

        combined = pop + offspring
        fronts = fast_non_dominated_sort(combined)
        for f in fronts:
            crowding_distance(f)

        new_pop: List[Chromosome] = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
            else:
                needed = pop_size - len(new_pop)
                sorted_f = sorted(front, key=lambda c: c.crowd, reverse=True)
                new_pop.extend(sorted_f[:needed])
                break
        pop = new_pop

        pf = [c for c in pop if c.rank == 1]
        f1_min = min(c.F1 for c in pf)
        f2_min = min(c.F2 for c in pf)
        history.append({
            'gen': gen, 'nfe': nfe, 'pf_size': len(pf),
            'F1_min': f1_min, 'F2_min': f2_min,
        })

        if verbose and (gen == 1 or gen % 10 == 0 or nfe >= params.max_evals):
            elapsed = time.time() - t0
            print(f'  {gen:>5}  {nfe:>7}  {len(pf):>6}  {f1_min:>8.1f}  '
                  f'{f2_min:>12.1f}  {elapsed:>8.1f}')

    if verbose:
        print(f'\n  Finished at exactly NFE={nfe} in {time.time()-t0:.1f}s')

    pareto_front = sorted(
        [c for c in pop if c.rank == 1 and (c._decoded or {}).get('feasible', False)],
        key=lambda c: c.F1
    )
    return pareto_front, history


# =============================================================================
# 8.  PERFORMANCE METRICS
# =============================================================================

def compute_MID(pareto: List[Chromosome]) -> float:
    """Mean Ideal Distance — closeness to origin (0,0)."""
    if not pareto:
        return float('inf')
    # Normalise by max values in front
    f1_max = max(c.F1 for c in pareto) or 1.0
    f2_max = max(c.F2 for c in pareto) or 1.0
    dists = [math.sqrt((c.F1/f1_max)**2 + (c.F2/f2_max)**2) for c in pareto]
    return sum(dists) / len(dists)


def compute_SNS(pareto: List[Chromosome]) -> float:
    """Spread of Non-dominated Solutions — diversity of Pareto front."""
    n = len(pareto)
    if n <= 1:
        return 0.0
    f1_max = max(c.F1 for c in pareto) or 1.0
    f2_max = max(c.F2 for c in pareto) or 1.0
    dists  = [math.sqrt((c.F1/f1_max)**2 + (c.F2/f2_max)**2) for c in pareto]
    mid    = sum(dists) / n
    var    = sum((d - mid)**2 for d in dists) / (n - 1)
    return math.sqrt(var)


# =============================================================================
# 9.  PLOTS
# =============================================================================

_CMAP_JOBS  = plt.cm.tab20.colors
_MAT_COLORS = ['#1f77b4','#d62728','#2ca02c','#ff7f0e',
               '#9467bd','#8c564b','#e377c2','#7f7f7f']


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


def plot_pareto(pareto: List[Chromosome],
                path: str = "nsga2_pareto.png"):
    """Standalone Pareto frontier scatter plot."""
    F1s = [c.F1 for c in pareto]
    F2s = [c.F2 for c in pareto]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(F1s, F2s, 'o-', color='steelblue', lw=2, ms=8)
    for f1, f2 in zip(F1s, F2s):
        ax.annotate(f'({f1:.0f},{f2:.0f})', (f1, f2),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("Makespan  $F^1$", fontsize=12)
    ax.set_ylabel("Total Cost  $F^2$", fontsize=12)
    ax.set_title("NSGA-II Pareto Frontier  —  MM-RCPSMOP-SSC", fontsize=12)
    ax.grid(True, ls='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Pareto plot           → {path}")


def plot_convergence(history: List[Dict],
                     path: str = "nsga2_convergence.png"):
    """Plot F1_min and F2_min over generations."""
    gens  = [h['gen']    for h in history]
    f1min = [h['F1_min'] for h in history]
    f2min = [h['F2_min'] for h in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(gens, f1min, color='steelblue', lw=1.5)
    ax1.set_ylabel("Min Makespan $F^1$", fontsize=10)
    ax1.set_title("NSGA-II Convergence", fontsize=11, fontweight='bold')
    ax1.grid(True, ls='--', alpha=0.4)

    ax2.plot(gens, f2min, color='darkorange', lw=1.5)
    ax2.set_ylabel("Min Cost $F^2$", fontsize=10)
    ax2.set_xlabel("Generation", fontsize=10)
    ax2.grid(True, ls='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Convergence plot      → {path}")


def _compute_cumulative_nr_consumption(sol: Dict,
                                       inst: ProjectInstance) -> Dict[int, List[float]]:
    """
    Compute cumulative nonrenewable (material) consumption over time.

    For each material k and each time period t, the cumulative consumption is
    the total quantity of material k consumed by all activities whose execution
    overlaps [0, t], weighted by the gradual-consumption model:
        consumed_by_i_up_to_t = r[i,k,m] * min(t - start_i + 1, dur_i) / dur_i

    This matches the inventory model: material is consumed uniformly at rate
    u_ikm = r_ikm / d_im per period while the activity is in progress.
    """
    T   = inst.T
    N   = inst.N
    cum = {k: [0.0] * (T + 1) for k in range(1, inst.K + 1)}

    for i in range(1, N + 1):
        if i not in sol['start']:
            continue
        m   = sol['mode'][i]
        st  = sol['start'][i]
        dur = inst.d[i, m]
        if dur == 0:
            continue
        for k in range(1, inst.K + 1):
            req = inst.r.get((i, k, m), 0.0)
            if req == 0.0:
                continue
            rate = req / dur          # gradual consumption rate per period
            for t in range(T + 1):
                periods_active = max(0, min(t - st + 1, dur))
                cum[k][t] += rate * periods_active

    return cum


def plot_solution_dashboard(sol:  Dict,
                             inst: ProjectInstance,
                             title_suffix: str = "",
                             path: str = "nsga2_dashboard.png"):
    """
    Four-row combined figure:
      (a) Gantt chart
      (b) Renewable resource utilisation per period
      (c) Material on-hand inventory profile
      (d) Cumulative nonrenewable material consumption vs global budget R_k
    """
    N        = inst.N
    T        = inst.T
    makespan = int(sol['F1'])
    acts     = list(range(2, N))
    times    = list(range(0, T + 1))
    x_max    = makespan + max(6, int(makespan * 0.12))

    # ── figure sizing ─────────────────────────────────────────────────────────
    n_acts  = len(acts)
    gantt_h = max(6.0, n_acts * 0.28)
    total_h = gantt_h + 6.5      # extra height for 4 panels

    fig = plt.figure(figsize=(18, total_h), constrained_layout=False)
    fig.suptitle(
        f"NSGA-II  —  Solution Dashboard"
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
    ax_gantt.set_title("(a)  Gantt Chart", fontsize=11, loc='left',
                       fontweight='bold')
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
        ax_renew.fill_between(times, usage, step='post',
                               color=col, alpha=0.20, zorder=2)
        ax_renew.axhline(inst.R_R[j], color=col, ls='--', lw=1.2,
                          label=f'R{j} cap={inst.R_R[j]}', zorder=4)

    ax_renew.set_ylabel("Units", fontsize=10)
    ax_renew.set_title("(b)  Renewable Resource Utilisation",
                       fontsize=11, loc='left', fontweight='bold')
    ax_renew.legend(fontsize=8, loc='upper right',
                    ncol=min(inst.JR * 2, 4))
    ax_renew.grid(True, ls='--', alpha=0.35, zorder=1)
    ax_renew.set_ylim(bottom=0)

    # ── (c) Material on-hand inventory ────────────────────────────────────────
    if sol.get('inventory'):
        for k in range(1, inst.K + 1):
            col = _MAT_COLORS[(k-1) % len(_MAT_COLORS)]
            inv = [sol['inventory'].get((k, t), 0.0) for t in times]
            ax_inv.step(times, inv, where='post', color=col, lw=2.0,
                        label=f'N{k} inventory', zorder=3)
            ax_inv.fill_between(times, inv, step='post',
                                 color=col, alpha=0.12, zorder=2)
            ax_inv.axhline(inst.S[k], color=col, ls='--', lw=1.0, alpha=0.8,
                            label=f'N{k} storage cap={inst.S[k]:.0f}', zorder=4)

    ax_inv.set_ylabel("Quantity", fontsize=10)
    ax_inv.set_title("(c)  On-hand Material Inventory  (storage space constraint)",
                     fontsize=11, loc='left', fontweight='bold')
    ax_inv.legend(fontsize=7.5, loc='upper right',
                  ncol=min(inst.K * 2, 6), framealpha=0.85)
    ax_inv.grid(True, ls='--', alpha=0.35, zorder=1)
    ax_inv.set_ylim(bottom=0)

    # ── (d) Cumulative nonrenewable consumption ────────────────────────────────
    cum = _compute_cumulative_nr_consumption(sol, inst)
    cum_colors = ['#1f77b4','#d62728','#2ca02c','#ff7f0e','#9467bd','#8c564b']

    for k in range(1, inst.K + 1):
        col      = cum_colors[(k-1) % len(cum_colors)]
        cum_vals = cum[k]
        budget   = inst.R_NR[k]

        ax_cum.plot(times, cum_vals, color=col, lw=2.0,
                    label=f'N{k} consumed', zorder=3)
        ax_cum.fill_between(times, cum_vals, color=col, alpha=0.10, zorder=2)

        # Global budget ceiling — this is constraint C12
        ax_cum.axhline(budget, color=col, ls='--', lw=1.2, alpha=0.85,
                        label=f'N{k} budget R={budget}', zorder=4)

        # Annotate final consumption value at makespan
        final_val = cum_vals[min(makespan, T)]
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
                  ncol=min(inst.K * 2, 6), framealpha=0.85)
    ax_cum.grid(True, ls='--', alpha=0.35, zorder=1)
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
    print(f"  Solution dashboard    → {path}")


# =============================================================================
# 10.  MAIN
# =============================================================================

if __name__ == "__main__":

    # ── Locate .mm file ───────────────────────────────────────────────────────
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    mm_file  = os.path.join(BASE_DIR, "Allprobs", "j3010_2.mm")
    if not os.path.exists(mm_file):
        candidates = [
            os.path.join(BASE_DIR, "j3010_2.mm"),
        ]
        for c in candidates:
            if os.path.exists(c):
                mm_file = c
                break

    print(f"Instance file : {mm_file}\n")

    # ── Parse ─────────────────────────────────────────────────────────────────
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

    # ── NSGA-II parameters  (Taguchi-tuned defaults from Zhang & Cui 2021) ────
    params = NSGAIIParams(
        pop_size    = 150,
        max_evals   = 15000,
        p_cross     = 0.9,
        p_mut       = 0.2,
        p_mut_decay = 0.99,
        seed        = 42,
    )

    # ── Run ───────────────────────────────────────────────────────────────────
    pareto, history = run_nsga2(inst, params, verbose=True)

    # ── Metrics ───────────────────────────────────────────────────────────────
    mid = compute_MID(pareto)
    sns = compute_SNS(pareto)
    print(f"\n  Pareto front size : {len(pareto)}")
    print(f"  MID               : {mid:.4f}  (lower = better quality)")
    print(f"  SNS               : {sns:.4f}  (higher = better diversity)")

    # ── Print Pareto frontier table ───────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  PARETO FRONTIER")
    print("=" * 55)
    print(f"  {'#':>3}  {'Makespan F1':>12}  {'Total Cost F2':>14}")
    print("  " + "-" * 34)
    for idx, c in enumerate(pareto):
        print(f"  {idx+1:>3}  {c.F1:>12.1f}  {c.F2:>14.1f}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n  Generating plots ...")
    plot_pareto(pareto)
    plot_convergence(history)

    # Solution dashboard for every Pareto point
    for idx, c in enumerate(pareto):
        sol  = c._decoded
        if sol is None:
            evaluate(c, inst)
            sol = c._decoded
        sol['F2'] = c.F2
        plot_solution_dashboard(
            sol, inst,
            title_suffix = f"F1={c.F1:.0f}, F2={c.F2:.0f}",
            path         = f"nsga2_dashboard_F1_{int(c.F1):04d}.png",
        )

    print("\nDone.")
