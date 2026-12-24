"""Largest |d_eff| of a type-II k_p'=k_s' band at a fixed idler wavelength, found on the exact solution curve (Fig. 3).

At a fixed idler wavelength the directions with phase matching and k_p'=k_s' form a curve on the octant, along which the
signal wavelength changes. The atlas samples this curve at a few points only (10-nm grid), so a maximum taken over the grid
jumps between neighbouring samples. Here the curve is traced by continuation from the atlas points, up to the principal
planes (or to the end of the Sellmeier range), and the maximum is refined on it.

Writes ``<results>/atlas/band_maximum.csv`` (a few minutes on 4 cores), which make_figures.py reads for Fig. 3.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas"))   # code/atlas/: settings
from t1cat.paths import single_thread_blas
single_thread_blas()                                              # before numpy is imported

import numpy as np

from settings import wavelength_limits
from t1cat.atlas import describe_direction, phase_mismatch_and_gvm
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.materials import REGISTRY

MODES = INTERACTIONS["II_fsf"]
STEP = 0.04                      # continuation step in (s, ls/um): about 2 deg


def _residual(mat, li, x):
    dk, g, _ = phase_mismatch_and_gvm(mat, pump_wavelength(x[3], li), x[3], li, x[:3] / np.linalg.norm(x[:3]), MODES)
    return np.array([float(dk) * 1e-4, float(g["g_s"]) * 1e12 * 1e-2, x[:3] @ x[:3] - 1.0])


def _jacobian(mat, li, x):
    h = 1e-6
    return np.column_stack([(_residual(mat, li, x + h * e) - _residual(mat, li, x - h * e)) / (2 * h) for e in np.eye(4)])


def _correct(mat, li, x, row, value, jac=None):
    """Newton for the three equations plus row @ x = value; with ``jac``, first a few steps at that fixed Jacobian."""
    if jac is not None:
        inverse, y = np.linalg.inv(np.vstack([jac, row])), x
        for _ in range(10):
            f = np.append(_residual(mat, li, y), row @ y - value)
            if np.all(np.abs(f) < 1e-9):
                return y
            y = y - np.clip(inverse @ f, -0.05, 0.05)
    for _ in range(25):
        f = np.append(_residual(mat, li, x), row @ x - value)
        if np.all(np.abs(f) < 1e-10):
            return x
        try:
            dx = np.linalg.solve(np.vstack([_jacobian(mat, li, x), row]), -f)
        except np.linalg.LinAlgError:
            return None
        x = x + np.clip(dx, -0.05, 0.05)
    return x if np.all(np.abs(f) < 1e-7) else None


def _limits(mat):
    return next(wavelength_limits(name) for name in REGISTRY if REGISTRY[name] is mat)


def _in_range(mat, li, x):
    low, high = _limits(mat)
    return pump_wavelength(x[3], li) >= mat.lmin and low <= x[3] <= high


def _advance(mat, li, x, t, h, jac):
    """One step h along the tangent t: (point or None, end label or None). A step across a principal plane is solved on it."""
    y = _correct(mat, li, x + h * t, t, t @ x + h, jac)
    if y is None:
        return None, "fail"
    if np.any(y[:3] < 0):
        k = int(np.argmin(y[:3]))
        y = _correct(mat, li, x + (y - x) * x[k] / (x[k] - y[k]), np.eye(4)[k], 0.0)
        if y is None or np.any(y[:3] < -1e-9):
            return None, "fail"
        if not _in_range(mat, li, y):
            return None, "range"
        y[k] = 0.0
        return y, ("yz", "xz", "xy")[k]
    return (y, None) if _in_range(mat, li, y) else (None, "range")


def trace(mat, li, x0, step=STEP):
    """Points (sx, sy, sz, ls) of the solution curve through x0 inside the octant and the data range, in order, and the
    labels of its two ends ('yz', 'xz', 'xy' or 'range')."""
    x0 = _correct(mat, li, x0, np.array([0, 0, 0, 1.0]), x0[3])
    if x0 is None:
        return None
    halves, ends = [], []
    for sign in (1, -1):
        x, tangent, pts, end, h = x0, None, [], "stop", step
        while len(pts) < 400:
            jac = _jacobian(mat, li, x)
            t = np.linalg.svd(jac)[2][-1]
            t = t * (sign * np.sign(t[np.argmax(np.abs(t))]) if tangent is None else np.sign(t @ tangent))
            y, end = _advance(mat, li, x, t, h, jac)
            if end == "fail" and h > step / 40:                      # near an axis: shorter steps
                h /= 2; continue
            if y is not None:
                pts.append(y)
            if end:
                break
            x, tangent = y, t
        halves.append(pts); ends.append(end)
    return np.array(halves[1][::-1] + [x0] + halves[0]), (ends[1], ends[0])


def properties(mat, li, x):
    s = np.abs(x[:3]) / np.linalg.norm(x[:3])
    th, ph = np.degrees(np.arccos(min(1.0, s[2]))), np.degrees(np.arctan2(s[1], s[0]))
    v = describe_direction(mat, MODES, "g_s", pump_wavelength(x[3], li), x[3], li, th, ph)
    return dict(li=li, ls=x[3], theta=th, phi=ph, deff=v["deff"], rho_max=v["rho_max"])


def _refine(mat, li, a, b):
    """Maximum of |d_eff| on the curve between the points a and b (golden section)."""
    length = np.linalg.norm(b - a); t = (b - a) / length
    f = lambda u: properties(mat, li, _correct(mat, li, a + u * t, t, t @ a + u))
    lo, hi, g = 0.0, length, (5 ** 0.5 - 1) / 2
    for _ in range(16):
        u, w = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(u)["deff"] > f(w)["deff"]:
            hi = w
        else:
            lo = u
    return f((lo + hi) / 2)


def band_maximum(mat, li, seeds):
    """The point of largest |d_eff| on all solution curves at idler ``li``. ``seeds``: atlas rows (theta, phi, ls) at li.
    Key ``at``: 'inside', the principal plane, or 'range' if the curve is cut there by the Sellmeier range."""
    left = [np.array([np.sin(np.radians(t)) * np.cos(np.radians(p)), np.sin(np.radians(t)) * np.sin(np.radians(p)),
                      np.cos(np.radians(t)), w]) for t, p, w in seeds]
    best, curves = None, 0
    while left:
        c = trace(mat, li, left[0])
        if c is None:
            left.pop(0); continue
        pts, ends = c; curves += 1
        left = [q for q in left[1:] if np.min(np.linalg.norm(pts - q, axis=1)) > 0.75 * STEP]
        v = [properties(mat, li, x) for x in pts]
        d = np.array([r["deff"] for r in v])
        for k in range(len(v)):                                      # every local maximum: two can be nearly equal
            if (k and d[k] < d[k - 1]) or (k < len(v) - 1 and d[k] < d[k + 1]) or d[k] < 0.98 * d.max():
                continue
            r = dict(v[k], at=ends[0] if k == 0 else ends[1] if k == len(v) - 1 else "inside")
            if 0 < k < len(v) - 1:
                q = _refine(mat, li, pts[k - 1], pts[k + 1])
                r = dict(q, at="inside") if q["deff"] >= r["deff"] else r
            if best is None or r["deff"] > best["deff"]:
                best = r
    return None if best is None else dict(best, curves=curves)


def job(args):
    """One table row: the exact maximum at (crystal, idler), seeded with the atlas points at the nearest idler wavelength."""
    name, li, seeds = args
    r = band_maximum(REGISTRY[name], li, seeds)
    return dict(material=name, **(r or dict(li=li)))


def table(crystals, atlas_csv, workers, fine=0.002):
    """Maxima at every idler wavelength of the atlas, and in steps of ``fine`` (um) wherever the best direction moves to
    another plane or jumps (there the curves have a kink or a step)."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    seeds = {}
    for name in crystals:
        d = pd.read_csv(atlas_csv(name, "II_fsf")); d = d[d.cond == "g_s"]
        seeds[name] = {li: g[["theta", "phi", "ls"]].values for li, g in d.groupby("li")}
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(job, [(n, li, s) for n in crystals for li, s in seeds[n].items()], chunksize=8))
        coarse = pd.DataFrame(rows).dropna(subset=["deff"])
        extra = []
        for name, g in coarse.groupby("material"):
            g = g.sort_values("li").reset_index(drop=True)
            for i in range(1, len(g)):
                a, b = g.loc[i - 1], g.loc[i]
                if a["at"] != b["at"] or abs(a.theta - b.theta) > 8 or (abs(a.phi - b.phi) > 8 and min(a.theta, b.theta) > 10):
                    lo, hi = g.li[max(i - 5, 0)], g.li[min(i + 4, len(g) - 1)]
                    for li in np.arange(lo, hi, fine):
                        near = min(seeds[name], key=lambda q: abs(q - li))
                        if abs(near - li) > 1e-4:
                            extra.append((name, round(li, 5), seeds[name][near]))
        extra = list({(n, li): (n, li, s) for n, li, s in extra}.values())
        rows += list(pool.map(job, extra, chunksize=8))
    return pd.DataFrame(rows).dropna(subset=["deff"]).sort_values(["material", "li"]).reset_index(drop=True)


if __name__ == "__main__":
    from t1cat.paths import atlas_csv, results_dir, worker_count
    out = Path(results_dir()) / "atlas" / "band_maximum.csv"
    t = table(["KTP", "RTP", "KTA", "RTA", "CTA", "LBO", "BiBO", "YCOB"], atlas_csv, worker_count())
    t.round(6).to_csv(out, index=False)
    print("wrote", out, len(t))
