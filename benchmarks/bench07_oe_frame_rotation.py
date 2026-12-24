"""Bench 07: sensitivity of the featured points A-H of A. Gaydardzhiev, Opt. Express 34(26),
50621 (2026) (Table 1) to the wavelength-dependent rotation of the BiBO dielectric frame about b (= dielectric x).

Literature on the rotation:
  * Petrov et al., Laser Photon. Rev. 4, 53 (2010), doi:10.1002/lpor.200810075: the rotation of y, z
    "does not exceed +-1 deg" in the main transparency range;
  * Traum et al., Opt. Mater. Express 4, 57 (2014), doi:10.1364/OME.4.000057: ~1.5 deg in total for BiBO over
    0.4-1.5 um.
Material data: Sellmeier and Kleinman-averaged d of Petrov et al. (2010), Table 2, as in the OE paper.

Model: the crystal (and the cut) is fixed in the dielectric frame of a reference wavelength
lam0. At wavelength lam the principal axes y,z are rotated about x by alpha(lam)-alpha(lam0).
Indices: the Fresnel equation is solved with the direction expressed in the lam frame.
D vectors: computed in the lam frame and rotated back to the reference frame, in which the
d tensor is taken. Everything is done by monkeypatching t1cat.optics in THIS script only;
the package and the original bibojsa are not modified.

Models of alpha(lam) (span = alpha(0.4 um) - alpha(1.5 um)):
  inv2 : alpha ~ 1/lam^2 (saturates in the IR, Sellmeier-like)
  lin  : alpha ~ lam (no saturation, pessimistic for the 2.2-um point C)
"""
import sys, numpy as np
from scipy.optimize import brentq
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1cat.optics as O
from t1cat.materials import BIBO
from t1cat.gvm import delta_k, gvm, idler

_n_modes0, _eig0 = O.n_modes, O.eigenmodes
ROT = dict(on=False, model="inv2", span=1.5, lam0=0.6328)


def alpha_rad(lam):
    lam = np.asarray(lam, dtype=float)
    if ROT["model"] == "inv2":
        f = lambda l: -1.0 / l ** 2
    else:
        f = lambda l: l
    A = ROT["span"] / (f(1.5) - f(0.4))
    return np.radians(A * (f(lam) - f(ROT["lam0"])))


def _to_lam_frame(s, a):
    sx, sy, sz = s
    return np.array([sx * np.ones_like(a), np.cos(a) * sy + np.sin(a) * sz, -np.sin(a) * sy + np.cos(a) * sz])


def n_modes_rot(mat, lam, s):
    if not ROT["on"]:
        return _n_modes0(mat, lam, s)
    a = alpha_rad(lam)
    sl = _to_lam_frame(np.asarray(s, float), a)
    nx, ny, nz = mat.nxyz(lam)
    A_, B_, C_ = 1 / nx**2, 1 / ny**2, 1 / nz**2
    s1, s2, s3 = sl ** 2
    B = s1 * (B_ + C_) + s2 * (A_ + C_) + s3 * (A_ + B_)
    Cc = s1 * B_ * C_ + s2 * A_ * C_ + s3 * A_ * B_
    disc = np.sqrt(np.maximum(B * B - 4 * Cc, 0.0))
    return 1 / np.sqrt((B + disc) / 2), 1 / np.sqrt((B - disc) / 2)


def eigenmodes_rot(mat, lam, s):
    if not ROT["on"]:
        return _eig0(mat, lam, s)
    a = float(alpha_rad(lam))
    sl = _to_lam_frame(np.asarray(s, float), a)
    out = _eig0(mat, lam, sl)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])  # lam frame -> ref
    for m in out.values():
        for key in ("D", "E", "S"):
            m[key] = R @ m[key]
    return out


O.n_modes, O.eigenmodes = n_modes_rot, eigenmodes_rot

# ---------------------------------------------------------------- OE table points
# (name, plane, seq (idler, signal, pump), lp, ls, li, cut, condition, kind)
PTS = [
    ("A", "xz", "oeo", 0.6822, 1.364, 1.364, 45.97, "g_s", "deg"),
    ("B", "xz", "oeo", 0.7220, 1.156, 1.924, 41.36, "g_s", "nondeg"),
    ("G", "xz", "eoo", 0.5320, 0.774, 1.703, 67.74, "g_i", "nondeg"),
    ("C", "xz", "oeo", 1.1168, 2.234, 2.234, 46.11, "g_i", "deg"),
    ("H", "xy", "oee", 0.4640, 0.622, 1.824, 44.92, "g_i", "nondeg"),
    ("D", "xz", "oeo", 0.8696, 1.739, 1.739, 43.77, "g_sym", "deg"),
    ("K", "xz", "eoo", 0.8000, 1.336, 1.994, 48.23, "g_sym", "nondeg"),
    ("E", "xz", "ooe", 0.8187, 1.637, 1.637, 11.04, "g_s", "deg"),
]


def sdir(plane, ang):
    return O.direction(ang, 0.0) if plane == "xz" else O.direction(90.0, ang)


def modes_for(plane, seq, lp, ls, li, ang):
    """Map o/e to f/s at the nominal point (no rotation). o: D||y in x-z, D||z in x-y."""
    s = sdir(plane, ang)
    ax = 1 if plane == "xz" else 2
    pol_i, pol_s, pol_p = seq
    res = []
    for lam, pol in ((lp, pol_p), (ls, pol_s), (li, pol_i)):
        em = _eig0(BIBO, lam, s)
        o_mode = "f" if abs(em["f"]["D"][ax]) > 0.9 else "s"
        res.append(o_mode if pol == "o" else ("s" if o_mode == "f" else "f"))
    return tuple(res)


def pm_angle(plane, lp, ls, modes, guess, w=6.0):
    f = lambda t: delta_k(BIBO, lp, ls, sdir(plane, t), modes)
    grid = np.linspace(guess - w, guess + w, 49)
    v = [f(t) for t in grid]
    for j in range(len(grid) - 1):
        if v[j] * v[j + 1] < 0:
            return brentq(f, grid[j], grid[j + 1], xtol=1e-10)
    return np.nan


def cond_point(p, modes):
    """Solve PM + GVM condition. deg: unknown lp (ls=li=2lp); nondeg: lp fixed, unknown ls."""
    name, plane, seq, lp0, ls0, li0, ang0, cond, kind = p
    def F(x):
        lp, ls = (x, 2 * x) if kind == "deg" else (lp0, x)
        t = pm_angle(plane, lp, ls, modes, ang0)
        return gvm(BIBO, lp, ls, sdir(plane, t), modes)[cond] * 1e12
    x0 = lp0 if kind == "deg" else ls0
    grid = np.linspace(x0 * 0.96, x0 * 1.04, 41)
    v = np.array([F(x) for x in grid])
    roots = [brentq(F, grid[j], grid[j + 1], xtol=1e-9) for j in range(len(grid) - 1)
             if np.isfinite(v[j]) and np.isfinite(v[j + 1]) and v[j] * v[j + 1] < 0]
    if not roots:
        return np.nan, np.nan, np.nan
    x = min(roots, key=lambda r: abs(r - x0))
    lp, ls = (x, 2 * x) if kind == "deg" else (lp0, x)
    t = pm_angle(plane, lp, ls, modes, ang0)
    return x, t, O.deff(BIBO, lp, ls, idler(lp, ls), sdir(plane, t), *modes)


def run_point(p):
    name, plane, seq, lp, ls, li, ang, cond, kind = p
    modes = modes_for(plane, seq, lp, ls, li, ang)
    ROT["on"] = False
    t0 = pm_angle(plane, lp, ls, modes, ang)
    d0 = O.deff(BIBO, lp, ls, idler(lp, ls), sdir(plane, t0), *modes)
    x0, tc0, dc0 = cond_point(p, modes)
    return modes, t0, d0, x0, tc0, dc0


if __name__ == "__main__":
    print("Bench07: OE 622047 points vs dielectric-frame rotation about x (BiBO, LPR2010 Sellmeier)")
    print("columns: d_theta_PM at nominal wavelengths [deg]; d_deff/deff [%]; shift of the GVM-condition point")
    print("         dGVM_res: change of the GVM condition (fs/mm) at the nominal wavelengths and re-phase-matched cut\n"
      "         (deg/EPM-deg points: pump lp [nm]; nondegenerate: signal ls at fixed pump [nm]) and of its cut [deg]\n")
    base = {}
    print("Baseline (no rotation):")
    for p in PTS:
        modes, t0, d0, x0, tc0, dc0 = run_point(p)
        base[p[0]] = (modes, t0, d0, x0, tc0, dc0)
        print(f"  {p[0]} {p[1]} {p[2]} modes(p,s,i)={''.join(modes)} cut={t0:7.3f} (OE {p[6]}) |deff|={abs(d0):.3f}"
              f"  cond-point x={x0*1e3:8.2f} nm cut={tc0:7.3f}")
    scen = [("inv2", 1.5, 0.6328), ("inv2", -1.5, 0.6328), ("inv2", 1.5, 1.064), ("lin", 1.5, 0.6328),
            ("inv2", 3.0, 0.6328), ("lin", -3.0, 0.6328)]
    worst = {}
    for model, span, lam0 in scen:
        ROT.update(on=True, model=model, span=span, lam0=lam0)
        print(f"\nScenario model={model} span={span:+.1f} deg (0.4->1.5 um) lam0={lam0} um")
        for p in PTS:
            name, plane, seq, lp, ls, li, ang, cond, kind = p
            modes, t0, d0, x0, tc0, dc0 = base[name]
            t1 = pm_angle(plane, lp, ls, modes, ang)
            d1 = O.deff(BIBO, lp, ls, idler(lp, ls), sdir(plane, t1), *modes)
            x1, tc1, dc1 = cond_point(p, modes)
            g1 = gvm(BIBO, lp, ls, sdir(plane, t1), modes)
            ROT["on"] = False
            g0 = gvm(BIBO, lp, ls, sdir(plane, t0), modes)
            ROT["on"] = True
            dres = (g1[cond] - g0[cond]) * 1e12
            other = "g_i" if cond == "g_s" else "g_s"
            worst[(name, "dres")] = max(worst.get((name, "dres"), 0.0), abs(dres))
            worst[(name, "ref")] = abs(g0[other]) * 1e12
            a = [np.degrees(alpha_rad(l)) for l in (lp, ls, li)]
            r = (t1 - t0, 100 * (abs(d1) / abs(d0) - 1), (x1 - x0) * 1e3, tc1 - tc0)
            for k, v in zip(("dth", "dd", "dx", "dtc"), r):
                worst[(name, k)] = max(worst.get((name, k), 0.0), abs(v))
            print(f"  {name}: alpha(p,s,i)=({a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f}) deg | dtheta_PM={r[0]:+.4f} deg"
                  f" | d|deff|={r[1]:+.2f}% | dGVM_res={dres:+.2f} fs/mm | dx={r[2]:+.3f} nm | dcut={r[3]:+.4f} deg")
    ROT["on"] = False
    print("\nWorst case over scenarios (|max|):")
    for p in PTS:
        n = p[0]
        print(f"  {n}: dtheta_PM {worst[(n,'dth')]:.4f} deg, d|deff| {worst[(n,'dd')]:.2f}%,"
              f" dGVM residual {worst[(n,'dres')]:.2f} fs/mm (other arm {worst[(n,'ref')]:.1f}),"
              f" dx {worst[(n,'dx')]:.3f} nm, dcut {worst[(n,'dtc')]:.4f} deg")
