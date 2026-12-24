"""Are the edges of the off-plane bands the principal-plane curves? (Sec. 4.1)

For each column ls of an off-plane type-II band, the smallest and the largest li are edge points. Their distance to
the principal-plane curves (plane_curves.csv) is measured to the piecewise-linear POLYLINE of each curve, not to its
20-nm samples, and each edge point is classified as
    plane   within 15 nm of a principal-plane curve (1.5 grid steps),
    data    within 30 nm of the Sellmeier/cap limit of the data set (or pump within 10 nm of lmin),
    other   anything else, reported with its direction (fold lines of the band).
Writes band_edges.csv (every edge point) and band_edges_summary.csv (fractions per set and condition).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/: settings, analyze_atlas
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.paths import atlas_dir
from analyze_atlas import load_atlas, PLANE_CURVE_STEP
from settings import MAIN, CONDITIONS, wavelength_limits

PLANE_TOL_UM = 0.015          # edge on a plane curve
LIMIT_TOL_UM = 0.03           # edge at the data limit
# two samples of a plane curve on neighbouring ls columns belong to the same branch if their plane angles differ by
# < 3 deg and their li by < 0.25 um (steep g_s curves move ~50-60 nm in li per column)
SAME_BRANCH_ANGLE_DEG = 3.0
SAME_BRANCH_LI_UM = 0.25


def distance_to_segments(P, Q, X):
    """Distance from each point of X (n, 2) to the nearest of the segments P[k] -> Q[k] (m, 2)."""
    d = Q - P; length2 = (d ** 2).sum(1); length2[length2 == 0] = 1e-30
    t = np.clip(((X[:, None, :] - P[None]) * d[None]).sum(2) / length2[None], 0, 1)
    projection = P[None] + t[..., None] * d[None]
    return np.sqrt(((X[:, None, :] - projection) ** 2).sum(2)).min(1)


def plane_polyline(curves):
    """Segments (P, Q) joining each sample of the plane curves to its neighbours on the next ls column.

    A sample with no neighbour becomes a zero-length segment, so isolated points still count.
    """
    P, Q = [], []
    for _, g in curves.groupby("plane"):
        a = g[["ls", "li", "angle"]].values
        for k in range(len(a)):
            neighbours = a[(np.abs(a[:, 0] - a[k, 0] - PLANE_CURVE_STEP) < 1e-4)
                           & (np.abs(a[:, 2] - a[k, 2]) < SAME_BRANCH_ANGLE_DEG)
                           & (np.abs(a[:, 1] - a[k, 1]) < SAME_BRANCH_LI_UM)]
            for q in neighbours:
                P.append(a[k, :2]); Q.append(q[:2])
            if len(neighbours) == 0:
                P.append(a[k, :2]); Q.append(a[k, :2])
    return np.array(P), np.array(Q)


if __name__ == "__main__":
    plane_curves_table = pd.read_csv(atlas_dir() / "plane_curves.csv")
    rows, summary = [], []
    for name in MAIN:
        longest = wavelength_limits(name)[1]
        d = load_atlas(name, "II_fsf")
        for cond in CONDITIONS:
            off = d[(d.cond == cond) & (d.plane == "off")]
            curves = plane_curves_table[(plane_curves_table.material == name) & (plane_curves_table.inter == "II_fsf")
                                        & (plane_curves_table.cond == cond)]
            P, Q = plane_polyline(curves)
            edges = []
            for _, column in off.groupby("ls"):
                for idx in (column.li.idxmin(), column.li.idxmax()):
                    edges.append(off.loc[idx])
            edges = pd.DataFrame(edges)
            if not len(edges):
                continue
            X = edges[["ls", "li"]].values
            dist = distance_to_segments(P, Q, X) if len(P) else np.full(len(X), 9.0)
            at_limit = (X.max(1) > longest - LIMIT_TOL_UM) | (edges.lp.values < REGISTRY[name].lmin + 0.01)
            kind = np.where(dist <= PLANE_TOL_UM, "plane", np.where(at_limit, "data", "other"))
            edges = edges.assign(dist_nm=dist * 1e3, edge=kind, material=name)
            rows.append(edges)
            n = len(edges); counts = pd.Series(kind).value_counts()
            other = edges[edges.edge == "other"]
            summary.append(dict(material=name, cond=cond, edges=n, plane=counts.get("plane", 0) / n,
                                data_limit=counts.get("data", 0) / n, other=counts.get("other", 0) / n,
                                other_max_nm=other.dist_nm.max() if len(other) else 0,
                                other_dplane_median=other.dplane.median() if len(other) else np.nan))
    summary = pd.DataFrame(summary); summary.to_csv(atlas_dir() / "band_edges_summary.csv", index=False)
    pd.concat(rows).to_csv(atlas_dir() / "band_edges.csv", index=False)
    print(summary.round(3).to_string(index=False))
