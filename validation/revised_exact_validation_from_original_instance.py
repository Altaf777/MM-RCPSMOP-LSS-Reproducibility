import gurobipy as gp
from gurobipy import GRB
import csv
import math
import os

# =============================================================================
# REVISED EXACT VALIDATION MODEL
# MM-RCPSMOP-LSS
#
# Uses the exact numerical instance supplied in:
# "PSMO multi-mode mathematical model v5.1 Yan copy.py"
#
# Key corrections relative to the original validation code:
#   1. Start-and-mode decision is represented directly by x[i,m,t].
#   2. Material receipt is mode-specific: p[i,k,m,t].
#   3. No bilinear p*z term and therefore no w linearization is needed.
#   4. Order indicator delta[k,t] is linked in BOTH directions.
#   5. Zero-demand dummy activity/material pairs do not create fake orders.
#   6. Time zero is explicitly included.
#   7. Within-period material availability I[k,t] >= consumption[k,t] is enforced.
#   8. Total cost includes inventory + ordering + indirect project cost.
#   9. A true epsilon-constraint procedure generates the exact Pareto front.
#  10. Each solution is independently checked after optimization.
# =============================================================================


# =============================================================================
# 1. SETS
# =============================================================================

activities = list(range(1, 13))
source = 1
sink = 12
real_activities = list(range(2, 12))

materials = [1, 2, 3]
resources = [1, 2]

# Dummy activities need only one zero-duration mode.
M = {i: ([1] if i in (source, sink) else [1, 2]) for i in activities}

# Planning horizon from supplied code.
H = 35
T = list(range(H + 1))
execution_periods = list(range(H))

# Manuscript validation bound.
# This is treated explicitly as an author-imposed validation deadline,
# not as the planning horizon.
DD = 31


# =============================================================================
# 2. INSTANCE DATA
# =============================================================================

d = [
    [0,0], [1,2],
    [2,3], [4,5],
    [2,5], [5,7],
    [10,13], [10,11],
    [1,3], [9,11],
    [7,8], [0,0]
]

pred = {
    1: [], 2: [1], 3: [1],
    4: [2,3], 5: [1], 6: [1],
    7: [4], 8: [2,3],
    9: [4,5,6], 10: [4,5,6],
    11: [7,8], 12: [9,10,11]
}

# q[i-1][m-1][k-1] = material-k demand of activity i in mode m
q = [
    [[0, 0, 0], [0, 0, 0]],

    [[12, 10, 16], [4, 4, 2]],
    [[10, 7, 5],  [3, 3, 2]],
    [[14, 12, 8], [5, 5, 3]],
    [[9, 15, 6],  [3, 6, 2]],
    [[15, 13, 10],[6, 5, 4]],

    [[18, 10, 8], [7, 4, 3]],
    [[16, 12, 12],[6, 5, 4]],
    [[11, 14, 9], [4, 6, 3]],
    [[13, 11, 8], [5, 4, 3]],
    [[10, 8, 12], [4, 3, 5]],

    [[0, 0, 0], [0, 0, 0]]
]

# Renewable resource requirements r[i][m][resource]
r = {
    1:{1:{1:0,2:0}, 2:{1:0,2:0}},
    2:{1:{1:6,2:5}, 2:{1:5,2:3}},
    3:{1:{1:7,2:9}, 2:{1:6,2:5}},
    4:{1:{1:7,2:5}, 2:{1:5,2:5}},
    5:{1:{1:2,2:6}, 2:{1:2,2:5}},
    6:{1:{1:5,2:2}, 2:{1:5,2:2}},
    7:{1:{1:6,2:7}, 2:{1:3,2:6}},
    8:{1:{1:4,2:9}, 2:{1:4,2:8}},
    9:{1:{1:4,2:9}, 2:{1:3,2:8}},
    10:{1:{1:7,2:10}, 2:{1:5,2:9}},
    11:{1:{1:7,2:4}, 2:{1:5,2:5}},
    12:{1:{1:0,2:0}, 2:{1:0,2:0}}
}

R = {1: 10, 2: 15}
NR = {1: 128, 2: 112, 3: 84}

S = {1: 22, 2: 22, 3: 22}
OC = {1: 50, 2: 50, 3: 50}
IC = {1: 2, 2: 2, 3: 2}
CI = 50

# Feasible start times for each activity/mode.
T_im = {
    (i,m): list(range(0, H - d[i-1][m-1] + 1))
    for i in activities
    for m in M[i]
}


# =============================================================================
# 3. MODEL
# =============================================================================

model = gp.Model("Revised_MM_RCPSMOP_LSS_ExactValidation")

# Exact validation settings.
model.Params.MIPGap = 0.0
model.Params.NumericFocus = 1


# =============================================================================
# 4. DECISION VARIABLES
# =============================================================================

# x[i,m,t] = 1 if activity i starts at t in mode m
x = model.addVars(
    [(i,m,t)
     for i in activities
     for m in M[i]
     for t in T_im[i,m]],
    vtype=GRB.BINARY,
    name="x"
)

# z[i,m] = 1 if activity i uses mode m
z = model.addVars(
    [(i,m)
     for i in activities
     for m in M[i]],
    vtype=GRB.BINARY,
    name="z"
)

# p[i,k,m,t] = 1 if the full requirement of material k for activity i
# in selected mode m is received at time t.
p_index = [
    (i,k,m,t)
    for i in real_activities
    for k in materials
    for m in M[i]
    if q[i-1][m-1][k-1] > 0
    for t in T
]
p = model.addVars(p_index, vtype=GRB.BINARY, name="p")

# delta[k,t] = 1 if at least one positive receipt of material k occurs at t
delta = model.addVars(materials, T, vtype=GRB.BINARY, name="delta")

# I[k,t] = inventory after receipts at the beginning of t,
# before consumption during period t.
I = model.addVars(materials, T, lb=0.0, name="I")

# Project makespan
Cmax = model.addVar(lb=0.0, ub=H, vtype=GRB.INTEGER, name="Cmax")


# =============================================================================
# 5. MODE SELECTION AND STARTING
# =============================================================================

for i in activities:
    model.addConstr(
        gp.quicksum(z[i,m] for m in M[i]) == 1,
        name=f"OneMode_{i}"
    )

for i in activities:
    for m in M[i]:
        model.addConstr(
            gp.quicksum(x[i,m,t] for t in T_im[i,m]) == z[i,m],
            name=f"StartModeLink_{i}_{m}"
        )

# Dummy source starts at t=0.
model.addConstr(x[source,1,0] == 1, name="DummyStartAtZero")


def start_expr(i):
    return gp.quicksum(
        t * x[i,m,t]
        for m in M[i]
        for t in T_im[i,m]
    )


def duration_expr(i):
    return gp.quicksum(
        d[i-1][m-1] * z[i,m]
        for m in M[i]
    )


# =============================================================================
# 6. PRECEDENCE
# =============================================================================

for j in activities:
    for i in pred[j]:
        model.addConstr(
            start_expr(j) >= start_expr(i) + duration_expr(i),
            name=f"Precedence_{i}_{j}"
        )

# Since sink is a zero-duration dummy activity and succeeds all terminal
# branches, its start time is the project makespan.
model.addConstr(
    Cmax == start_expr(sink),
    name="MakespanDefinition"
)


# =============================================================================
# 7. RENEWABLE RESOURCES
# =============================================================================

for tau in execution_periods:
    for rr in resources:

        usage = gp.LinExpr()

        for i in real_activities:
            for m in M[i]:

                dur = d[i-1][m-1]
                req = r[i][m][rr]

                if req == 0:
                    continue

                for st in T_im[i,m]:
                    if st <= tau < st + dur:
                        usage += req * x[i,m,st]

        model.addConstr(
            usage <= R[rr],
            name=f"Renewable_{rr}_{tau}"
        )


# =============================================================================
# 8. GLOBAL NON-RENEWABLE MATERIAL LIMIT
# =============================================================================

for k in materials:
    model.addConstr(
        gp.quicksum(
            q[i-1][m-1][k-1] * z[i,m]
            for i in real_activities
            for m in M[i]
        ) <= NR[k],
        name=f"GlobalMaterial_{k}"
    )


# =============================================================================
# 9. MATERIAL RECEIPTS
# =============================================================================

for i in real_activities:
    for k in materials:
        for m in M[i]:

            demand = q[i-1][m-1][k-1]

            if demand <= 0:
                continue

            # Exactly one complete receipt if this mode is selected.
            model.addConstr(
                gp.quicksum(p[i,k,m,t] for t in T) == z[i,m],
                name=f"OneReceipt_{i}_{k}_{m}"
            )

            # Receipt no later than activity start.
            model.addConstr(
                gp.quicksum(t * p[i,k,m,t] for t in T)
                <=
                gp.quicksum(t * x[i,m,t] for t in T_im[i,m])
                + H * (1 - z[i,m]),
                name=f"ReceiptBeforeStart_{i}_{k}_{m}"
            )

            # Activity-level receipt implies period-level order.
            for t in T:
                model.addConstr(
                    p[i,k,m,t] <= delta[k,t],
                    name=f"ReceiptImpliesOrder_{i}_{k}_{m}_{t}"
                )

# Reverse implication: delta=1 only if at least one positive receipt occurs.
for k in materials:
    for t in T:

        relevant = [
            p[i,k,m,t]
            for i in real_activities
            for m in M[i]
            if q[i-1][m-1][k-1] > 0
        ]

        model.addConstr(
            delta[k,t] <= gp.quicksum(relevant),
            name=f"OrderImpliesReceipt_{k}_{t}"
        )


# =============================================================================
# 10. GRADUAL MATERIAL CONSUMPTION
# =============================================================================

def consumption_expr(k, tau):

    expr = gp.LinExpr()

    for i in real_activities:
        for m in M[i]:

            dur = d[i-1][m-1]
            demand = q[i-1][m-1][k-1]

            if dur <= 0 or demand <= 0:
                continue

            rate = demand / dur

            for st in T_im[i,m]:
                if st <= tau < st + dur:
                    expr += rate * x[i,m,st]

    return expr


def receipt_expr(k, t):

    expr = gp.LinExpr()

    for i in real_activities:
        for m in M[i]:

            demand = q[i-1][m-1][k-1]

            if demand > 0:
                expr += demand * p[i,k,m,t]

    return expr


# =============================================================================
# 11. INVENTORY BALANCE AND STORAGE
# =============================================================================

for k in materials:

    # Initial physical inventory before t=0 receipts is zero.
    # I[k,0] is inventory immediately AFTER t=0 receipts.
    model.addConstr(
        I[k,0] == receipt_expr(k,0),
        name=f"InitialInventory_{k}"
    )

    # Inventory carried from one period to the next.
    for t in range(1, H + 1):

        model.addConstr(
            I[k,t]
            ==
            I[k,t-1]
            - consumption_expr(k,t-1)
            + receipt_expr(k,t),
            name=f"InventoryBalance_{k}_{t}"
        )

    # Storage capacity.
    for t in T:
        model.addConstr(
            I[k,t] <= S[k],
            name=f"Storage_{k}_{t}"
        )

    # Explicit within-period material availability.
    # Prevents future receipts from compensating for a material shortage
    # in the current execution period.
    for t in execution_periods:
        model.addConstr(
            I[k,t] >= consumption_expr(k,t),
            name=f"MaterialAvailability_{k}_{t}"
        )


# =============================================================================
# 12. OBJECTIVES
# =============================================================================

InventoryCost = gp.quicksum(
    IC[k] * I[k,t]
    for k in materials
    for t in T
)

OrderingCost = gp.quicksum(
    OC[k] * delta[k,t]
    for k in materials
    for t in T
)

IndirectCost = CI * Cmax

TotalCost = InventoryCost + OrderingCost + IndirectCost


# =============================================================================
# 13. INDEPENDENT SOLUTION VALIDATION
# =============================================================================

def validate_current_solution(tol=1e-6):

    start = {}
    mode = {}

    for i in activities:

        selected = [
            m for m in M[i]
            if z[i,m].X > 0.5
        ]
        assert len(selected) == 1, f"Mode assignment invalid for activity {i}"
        mode[i] = selected[0]

        starts = [
            t for t in T_im[i,mode[i]]
            if x[i,mode[i],t].X > 0.5
        ]
        assert len(starts) == 1, f"Start assignment invalid for activity {i}"
        start[i] = starts[0]

    # Precedence
    for j in activities:
        for i in pred[j]:
            finish_i = start[i] + d[i-1][mode[i]-1]
            assert finish_i <= start[j] + tol, \
                f"Precedence violation {i}->{j}"

    # Renewable resources
    for tau in execution_periods:
        for rr in resources:

            use = sum(
                r[i][mode[i]][rr]
                for i in real_activities
                if start[i] <= tau < start[i] + d[i-1][mode[i]-1]
            )

            assert use <= R[rr] + tol, \
                f"Renewable violation resource={rr}, time={tau}"

    # Global material
    for k in materials:

        total = sum(
            q[i-1][mode[i]-1][k-1]
            for i in real_activities
        )

        assert total <= NR[k] + tol, \
            f"Global material violation material={k}"

    # Receipts and inventory reconstructed independently
    arrivals = {
        k: [0.0] * (H + 1)
        for k in materials
    }

    for i in real_activities:
        m = mode[i]

        for k in materials:

            demand = q[i-1][m-1][k-1]

            if demand <= 0:
                continue

            receipt_times = [
                t for t in T
                if p[i,k,m,t].X > 0.5
            ]

            assert len(receipt_times) == 1, \
                f"Receipt count invalid activity={i}, material={k}"

            ot = receipt_times[0]

            assert ot <= start[i] + tol, \
                f"Late receipt activity={i}, material={k}"

            arrivals[k][ot] += demand

    independent_inventory = {
        k: [0.0] * (H + 1)
        for k in materials
    }

    max_inventory = {k: 0.0 for k in materials}

    for k in materials:

        running = arrivals[k][0]

        independent_inventory[k][0] = running

        for t in execution_periods:

            # Storage after receipt, before consumption.
            assert running <= S[k] + tol, \
                f"Storage violation material={k}, time={t}"

            consumption = sum(
                q[i-1][mode[i]-1][k-1] / d[i-1][mode[i]-1]
                for i in real_activities
                if start[i] <= t < start[i] + d[i-1][mode[i]-1]
            )

            assert running + tol >= consumption, \
                f"Material shortage material={k}, time={t}"

            max_inventory[k] = max(max_inventory[k], running)

            running -= consumption
            running += arrivals[k][t+1]

            independent_inventory[k][t+1] = running

        assert running >= -tol

    # Compare reconstructed inventory to model inventory.
    for k in materials:
        for t in T:
            assert abs(
                independent_inventory[k][t] - I[k,t].X
            ) <= 1e-5, \
                f"Inventory reconstruction mismatch k={k}, t={t}"

    # Cmax
    assert abs(Cmax.X - start[sink]) <= tol

    return {
        "start": start,
        "mode": mode,
        "max_inventory": max_inventory,
    }


# =============================================================================
# 14. EXACT EPSILON-CONSTRAINT PROCEDURE
# =============================================================================

# -------------------------------------------------------------------------
# Step A: find the globally minimum makespan
# -------------------------------------------------------------------------

model.setObjective(Cmax, GRB.MINIMIZE)
model.optimize()

if model.Status != GRB.OPTIMAL:
    raise RuntimeError(
        "The minimum-makespan problem was not solved to proven optimality."
    )

minimum_makespan = int(round(Cmax.X))

print("\n" + "=" * 78)
print(f"PROVEN MINIMUM MAKESPAN = {minimum_makespan}")
print("=" * 78)

if minimum_makespan > DD:
    raise RuntimeError(
        f"Minimum makespan {minimum_makespan} exceeds validation deadline DD={DD}."
    )

# -------------------------------------------------------------------------
# Step B: minimize total cost at each makespan upper bound epsilon
# -------------------------------------------------------------------------

epsilon_constraint = model.addConstr(
    Cmax <= minimum_makespan,
    name="EpsilonMakespan"
)

model.setObjective(TotalCost, GRB.MINIMIZE)

records = []

for epsilon in range(minimum_makespan, DD + 1):

    epsilon_constraint.RHS = epsilon

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        print(f"epsilon={epsilon}: no proven optimum")
        continue

    validation = validate_current_solution()

    record = {
        "epsilon": epsilon,
        "F1": int(round(Cmax.X)),
        "F2": float(TotalCost.getValue()),
        "InventoryCost": float(InventoryCost.getValue()),
        "OrderingCost": float(OrderingCost.getValue()),
        "IndirectCost": float(IndirectCost.getValue()),
        "Runtime_s": float(model.Runtime),
        "MIPGap": float(model.MIPGap),
        "NodeCount": float(model.NodeCount),
        "Status": int(model.Status),
    }

    records.append(record)

    print(
        f"epsilon={epsilon:2d} | "
        f"F1={record['F1']:2d} | "
        f"F2={record['F2']:.4f} | "
        f"Inventory={record['InventoryCost']:.4f} | "
        f"Ordering={record['OrderingCost']:.4f} | "
        f"Indirect={record['IndirectCost']:.4f} | "
        f"Gap={record['MIPGap']:.6f} | "
        f"Runtime={record['Runtime_s']:.3f}s"
    )


# =============================================================================
# 15. REMOVE DUPLICATES AND IDENTIFY NON-DOMINATED POINTS
# =============================================================================

unique = {}

for rec in records:
    key = (rec["F1"], round(rec["F2"], 8))
    unique[key] = rec

candidates = list(unique.values())
pareto = []

for a in candidates:

    dominated = False

    for b in candidates:

        if a is b:
            continue

        if (
            b["F1"] <= a["F1"]
            and b["F2"] <= a["F2"] + 1e-8
            and (
                b["F1"] < a["F1"]
                or b["F2"] < a["F2"] - 1e-8
            )
        ):
            dominated = True
            break

    if not dominated:
        pareto.append(a)

pareto.sort(key=lambda r: (r["F1"], r["F2"]))


print("\n" + "=" * 78)
print(f"EXACT PARETO FRONT CONDITIONAL ON DD = {DD}")
print("=" * 78)

for rec in pareto:
    print(
        f"(F1, F2) = ({rec['F1']}, {rec['F2']:.4f})"
        f"  [Inv={rec['InventoryCost']:.4f}, "
        f"Order={rec['OrderingCost']:.4f}, "
        f"Indirect={rec['IndirectCost']:.4f}]"
    )


# =============================================================================
# 16. EXPORT REPRODUCIBILITY TABLES
# =============================================================================

output_dir = "revised_exact_validation_outputs"
os.makedirs(output_dir, exist_ok=True)

all_results_file = os.path.join(
    output_dir,
    "epsilon_constraint_all_results.csv"
)

pareto_file = os.path.join(
    output_dir,
    "exact_pareto_front.csv"
)

fields = [
    "epsilon",
    "F1",
    "F2",
    "InventoryCost",
    "OrderingCost",
    "IndirectCost",
    "Runtime_s",
    "MIPGap",
    "NodeCount",
    "Status",
]

with open(all_results_file, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

with open(pareto_file, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows(pareto)

print("\nFiles written:")
print(all_results_file)
print(pareto_file)
