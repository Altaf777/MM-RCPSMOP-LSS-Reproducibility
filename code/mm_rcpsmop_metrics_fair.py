"""Fair, common-reference metrics for the MM-RCPSMOP-LSS study.

The key rule is that normalization bounds are computed ONCE from the pooled
set of Pareto points involved in the comparison/tuning experiment.  Individual
algorithms/runs must not normalize against their own fronts.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, log10, sqrt
from typing import Iterable, List, Sequence, Tuple, Any

Point = Tuple[float, float]


@dataclass(frozen=True)
class Bounds2D:
    f1_min: float
    f1_max: float
    f2_min: float
    f2_max: float


def _to_point(x: Any) -> Point:
    """Accept a Chromosome-like object, tuple/list, or dict with F1/F2."""
    if hasattr(x, "F1") and hasattr(x, "F2"):
        return float(x.F1), float(x.F2)
    if isinstance(x, dict):
        return float(x["F1"]), float(x["F2"])
    return float(x[0]), float(x[1])


def points(front: Iterable[Any]) -> List[Point]:
    return [_to_point(x) for x in front]


def pooled_bounds(fronts: Iterable[Iterable[Any]]) -> Bounds2D:
    """Bounds from ALL points in all pooled fronts, not front-specific bounds."""
    pts: List[Point] = []
    for front in fronts:
        pts.extend(points(front))
    if not pts:
        raise ValueError("Cannot compute bounds from an empty pooled set.")
    f1 = [p[0] for p in pts]
    f2 = [p[1] for p in pts]
    return Bounds2D(min(f1), max(f1), min(f2), max(f2))


def normalize_point(p: Any, b: Bounds2D) -> Point:
    f1, f2 = _to_point(p)
    r1 = b.f1_max - b.f1_min
    r2 = b.f2_max - b.f2_min
    n1 = 0.0 if abs(r1) < 1e-12 else (f1 - b.f1_min) / r1
    n2 = 0.0 if abs(r2) < 1e-12 else (f2 - b.f2_min) / r2
    return n1, n2


def nondominated_2d(front: Iterable[Any]) -> List[Point]:
    """Unique nondominated points for a 2-objective minimization problem."""
    pts = sorted(set(points(front)), key=lambda p: (p[0], p[1]))
    nd: List[Point] = []
    best_f2 = float("inf")
    for p in pts:
        if p[1] < best_f2 - 1e-12:
            nd.append(p)
            best_f2 = p[1]
    return nd


def compute_mid(front: Iterable[Any], b: Bounds2D) -> float:
    pts = points(front)
    if not pts:
        return float("inf")
    return sum(hypot(*normalize_point(p, b)) for p in pts) / len(pts)


def compute_hv_2d(front: Iterable[Any], b: Bounds2D,
                  reference: Point = (1.1, 1.1)) -> float:
    """Exact 2-D hypervolume for minimization after common normalization."""
    npts = [normalize_point(p, b) for p in points(front)]
    # Filter to the reference rectangle (pooled bounds normally keep points in [0,1]).
    npts = [
        (max(0.0, x), max(0.0, y))
        for x, y in npts
        if x <= reference[0] + 1e-12 and y <= reference[1] + 1e-12
    ]
    if not npts:
        return 0.0
    nd = nondominated_2d(npts)
    hv = 0.0
    prev_y = reference[1]
    for x, y in nd:
        if y < prev_y:
            hv += max(reference[0] - x, 0.0) * max(prev_y - y, 0.0)
            prev_y = y
    return max(hv, 0.0)


def compute_dm(front: Iterable[Any], b: Bounds2D) -> float:
    npts = [normalize_point(p, b) for p in points(front)]
    if not npts:
        return 0.0
    xs = [p[0] for p in npts]
    ys = [p[1] for p in npts]
    return hypot(max(xs) - min(xs), max(ys) - min(ys))


def compute_sm(front: Iterable[Any], b: Bounds2D) -> float:
    """SD of consecutive Euclidean distances after sorting by normalized F1."""
    npts = sorted(set(normalize_point(p, b) for p in points(front)))
    n = len(npts)
    if n < 3:
        return float("nan")
    gaps = [hypot(npts[i+1][0]-npts[i][0], npts[i+1][1]-npts[i][1])
            for i in range(n-1)]
    mean_gap = sum(gaps) / len(gaps)
    return sqrt(sum((d-mean_gap)**2 for d in gaps) / (len(gaps)-1)) \
        if len(gaps) > 1 else float("nan")


def larger_better_sn(values: Sequence[float], eps: float = 1e-12) -> float:
    """Taguchi larger-the-better S/N ratio."""
    if not values:
        return float("nan")
    vals = [max(float(v), eps) for v in values]
    return -10.0 * log10(sum(1.0/(v*v) for v in vals) / len(vals))
