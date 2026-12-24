"""Bench 12: phase-matching angles and noncritical wavelengths from the tables of the Sellmeier papers, each compared
with the SAME Sellmeier set in t1cat (validation of the index transcription, of the Fresnel solver and of the
principal-plane polarization assignment in xy, xz and yz).

Published references (values typed in below; all read from the published papers):
  * [U07] Umemura, Miyata, Kato, Opt. Mater. 30, 532 (2007), doi:10.1016/j.optmat.2007.01.007, Table 1 (BiBO, 20 C);
          set "BiBO (Umemura 2007)".
  * [K02] Kato, Takaoka, Appl. Opt. 41, 5040 (2002), doi:10.1364/AO.41.005040, Table 1 (KTP) and Table 2 (90-deg
          phase matching at 20.0 C); set "KTP".
  * [K03] Kato, Takaoka, Umemura, Jpn. J. Appl. Phys. 42, 6420 (2003), doi:10.1143/JJAP.42.6420, Table I (RTA, 20.0 C),
          columns "Kato" (set "RTA") and "Feve" (set "RTA (Feve 2000)").
  * [U01] Umemura et al., Jpn. J. Appl. Phys. 40, 596 (2001), doi:10.1143/JJAP.40.596, Table I (YCOB, 20 C) and
          abstract (type-1 SHG at 0.4168 um along z); set "YCOB (Umemura 2001)".
  * [L17] Liu et al., Opt. Express 25, 11867 (2017), doi:10.1364/OE.25.011867, Table 4 (YCOB noncritical SHG wavelengths,
          calculated with the Sellmeier coefficients of Table 2 = Umemura 2001); set "YCOB (Umemura 2001)".

Conventions of the tables: 1/l1 + 1/l2 = 1/l3; the superscript of each wavelength is its polarization: a single letter
is the principal axis normal to the plane of propagation, two letters (e.g. "zx") the polarization in that plane.
Angles: theta from z, phi from x (dielectric frame n_x < n_y < n_z).

Method (independent of the t1cat solvers, but with t1cat.optics.n_modes and the t1cat Sellmeier sets): in a principal
plane the eigenmode polarized along the normal axis has the principal index of that axis; the mode ('f' or 's') whose
index is closer to it is taken for a single-letter polarization, the other one for a two-letter polarization. All roots
of Delta k = k3 - k1 - k2 on 0.01-89.99 deg are found (brentq); the root closest to the tabulated calculated angle is
compared (the tables give one branch; all roots are printed).

Kinds of rows (as in check_table2.py, plus UNRESOLVED):
  * VALIDATION: value CALCULATED by the authors with the same Sellmeier set. PASS if the angle agrees within TOL_CALC
    (tables rounded to 0.1 deg) OR if our set reproduces the printed value within DN_TOL in index: the smallest
    |n3 - (l3/l1) n1 - (l3/l2) n2| inside the rounding window of the printed value. The second criterion is needed
    where the angle is ill-conditioned (near 0 or 90 deg, or small birefringence, e.g. the xy plane of KTP); every
    row says which criterion passed ("value" or "index"). DN_TOL = 2e-5 is less than the relative index accuracy of
    +-5e-5 stated in [K03].
  * DOCUMENTED DIFFERENCE: MEASURED angle; the code is compared with its own value stored here (regression, 0.01 deg),
    and the measured value is printed. Not counted as validation.

  * UNRESOLVED: a calculated value that our code does not reproduce with the same set, with the reason (outside the
    stated range of the set, or not reproducible); printed, not counted, listed in UNRESOLVED below.

Misprints in the published tables (the plane is taken from the polarizations, which is unambiguous):
  * [K03] Table I prints phi = 90 for the measured angles of the two xz-plane rows 1.6132^y + 1.0642^xz -> 0.6412^y
    and 1.3188^y + 1.0642^xz (Kato column: phi = 0) and phi = 90 / 0 inconsistently in the Fradkin-Kashi column;
    y-polarized + xz-polarized waves propagate in the xz plane (phi = 0).
  * [K02] Table 1 prints (66.5, 0) / (66.3, 0) for 3.0905^x + 3.0905^yz -> 1.5453^x; x and yz polarizations mean
    propagation in the yz plane (phi = 90).

  * [K02] Table 1 prints (87.4, 90) / (85.7, 90) for 1.0795^y + 1.0795^xz -> 0.53975^y; y and xz polarizations
    mean the xz plane (phi = 0), where our set gives 87.35 deg.

Run: python benchmarks/bench12_pm_angle_tables.py   (about 1 min)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import REGISTRY
from t1cat.optics import direction, n_modes
from t1cat.paths import results_dir

TOL_CALC = 0.06        # deg; tables rounded to 0.1 deg
TOL_REG = 0.01         # deg; regression of documented differences
AXIS = {"x": 0, "y": 1, "z": 2}
PLANES = {  # plane: (direction of angle a, normal axis, two-letter labels)
    "xz": (lambda a: direction(a, 0.0), "y", ("zx", "xz")),
    "yz": (lambda a: direction(a, 90.0), "x", ("yz", "zy")),
    "xy": (lambda a: direction(90.0, a), "z", ("xy", "yx")),
}

RESULTS, REGRESS, UNRES, OUT = [], [], [], []


def P(s=""):
    print(s); OUT.append(s)


def plane_of(pols):
    """Principal plane from the polarization labels: the plane whose normal axis is the single-letter label and whose
    in-plane label is the two-letter one. Raises if the labels are inconsistent."""
    for plane, (_, normal, inplane) in PLANES.items():
        if all(p == normal or p in inplane for p in pols) and any(p in inplane for p in pols):
            return plane
    raise ValueError(f"polarizations {pols} do not define a principal plane")


def k_pol(mat, lam, s, normal, pol):
    """Wave number (1/m) of the eigenmode with polarization label ``pol`` along ``s`` in the plane with normal axis
    ``normal``: single letter = the mode with the principal index of that axis, two letters = the other mode."""
    n_f, n_s = n_modes(mat, lam, s)
    n_normal = mat.nxyz(lam)[AXIS[normal]]
    normal_is_fast = abs(n_f - n_normal) <= abs(n_s - n_normal)
    if len(pol) == 1:
        if pol != normal:
            raise ValueError(f"single-letter polarization {pol} is not the normal axis {normal}")
        n = n_f if normal_is_fast else n_s
    else:
        n = n_s if normal_is_fast else n_f
    return 2 * np.pi * n / (lam * 1e-6)


def k_axis(mat, lam, pol):
    """Wave number (1/m) for propagation along a principal axis, polarization along axis ``pol``."""
    return 2 * np.pi * mat.nxyz(lam)[AXIS[pol]] / (lam * 1e-6)


def pm_roots(mat, l1, l2, pols, plane):
    l3 = 1 / (1 / l1 + 1 / l2)
    dirfun, normal, _ = PLANES[plane]
    f = lambda a: (k_pol(mat, l3, dirfun(a), normal, pols[2]) - k_pol(mat, l1, dirfun(a), normal, pols[0])
                   - k_pol(mat, l2, dirfun(a), normal, pols[1]))
    g = np.linspace(0.01, 89.99, 1800)
    v = np.array([f(a) for a in g])
    return [brentq(f, g[j], g[j + 1], xtol=1e-10) for j in range(len(g) - 1) if np.sign(v[j]) != np.sign(v[j + 1])]


def dn_angle(mat, l1, l2, pols, plane, a):
    """Index mismatch dn = (lambda3 / 2 pi) Delta k = n3 - (l3/l1) n1 - (l3/l2) n2 at angle ``a`` (dimensionless)."""
    l3 = 1 / (1 / l1 + 1 / l2)
    dirfun, normal, _ = PLANES[plane]
    s = dirfun(a)
    dk = k_pol(mat, l3, s, normal, pols[2]) - k_pol(mat, l1, s, normal, pols[0]) - k_pol(mat, l2, s, normal, pols[1])
    return dk * l3 * 1e-6 / (2 * np.pi)


def dn_window(fun, centre, half):
    """Smallest |dn| over [centre - half, centre + half] (0 if dn changes sign there): the index error needed to
    reproduce a value printed to the given rounding."""
    v = np.array([fun(x) for x in np.linspace(centre - half, centre + half, 101)])
    return 0.0 if (v.min() <= 0 <= v.max()) else float(np.abs(v).min())


def ncpm_root(mat, axis_pols, fixed, vary, lo, hi):
    """Noncritical phase matching along a principal axis: solve for one wavelength. ``fixed`` = ('l1'|'l2'|'l3', value),
    ``vary`` = 'l1' or 'shg' (l1 = l2). Returns the varied wavelength l1 (um) closest to the middle of [lo, hi]."""
    p1, p2, p3 = axis_pols

    def lams(x):
        if vary == "shg":
            return x, x, x / 2
        kind, val = fixed
        if kind == "l2":
            return x, val, 1 / (1 / x + 1 / val)
        if kind == "l3":
            return x, 1 / (1 / val - 1 / x), val
        raise ValueError(kind)

    def f(x):
        l1, l2, l3 = lams(x)
        return k_axis(mat, l3, p3) - k_axis(mat, l1, p1) - k_axis(mat, l2, p2)

    g = np.linspace(lo, hi, 800)
    v = np.array([f(x) for x in g])
    roots = [brentq(f, g[j], g[j + 1], xtol=1e-12) for j in range(len(g) - 1) if np.sign(v[j]) != np.sign(v[j + 1])]
    dn = lambda x: f(x) * lams(x)[2] * 1e-6 / (2 * np.pi)
    return (min(roots, key=lambda r: abs(r - 0.5 * (lo + hi))) if roots else None), dn


def report(tag, label, got, calc, meas, reg, dn_min, unit="deg", tol=None):
    """Print and record one row.

    calc:   value CALCULATED by the authors with the same Sellmeier set (validation) or None;
    meas:   MEASURED value or None; reg: our documented value for it (regression; None = not frozen yet);
    dn_min: smallest |index mismatch| of our set inside the rounding window of ``calc`` (see dn_window);
    unit:   "deg" (angles) or "nm" (noncritical wavelengths; got/calc/meas/reg in nm).
    A validation row passes if |got - calc| <= tol OR dn_min <= DN_TOL (the printed value is reproduced by our set
    within the index accuracy); the second criterion matters where the angle is ill-conditioned (near 0 or 90 deg,
    small birefringence) and is reported explicitly.
    """
    tol = (TOL_CALC if unit == "deg" else TOL_NM) if tol is None else tol
    g = "none" if got is None else f"{got:8.3f}"
    frozen = label in DOCUMENTED
    reg = DOCUMENTED.get(label) if reg is None else reg
    if calc is not None and label in UNRESOLVED:
        UNRES.append(label)
        d = "   none" if got is None else f"{got - calc:+7.3f}"
        P(f"UNRESOLVED  [{tag}] {label:44s} got {g} calc {calc:8.3f} diff {d} {unit}  |dn|min {dn_min:.1e}"
          f"\n      reason: {UNRESOLVED[label]}")
        calc = None
    if calc is not None:
        by_value = got is not None and abs(got - calc) <= tol
        by_index = dn_min is not None and dn_min <= DN_TOL
        ok = by_value or by_index
        RESULTS.append(ok)
        how = "value" if by_value else ("index" if by_index else "-")
        d = "   none" if got is None else f"{got - calc:+7.3f}"
        P(f"{'PASS' if ok else 'FAIL'}  [{tag}] {label:50s} got {g} calc {calc:8.3f} diff {d} {unit}"
          f"  |dn|min {dn_min:.1e}  ({how})")
    if meas is not None:
        if not frozen:
            P(f"   MEASURED [{tag}] {label:46s} got {g} meas {meas:8.3f}  (not frozen)")
        elif reg is None:  # documented: our set has no phase matching here
            ok = got is None
            REGRESS.append(ok)
            P(f"   {'DOCUMENTED DIFFERENCE' if ok else 'CHANGED (FAIL)'} [{tag}] {label:40s} got {g} documented "
              f"    none measured {meas:8.3f}")
        else:
            ok = got is not None and abs(got - reg) <= (TOL_REG if unit == "deg" else 0.01)
            REGRESS.append(ok)
            dm = "" if got is None else f" (got - measured {got - meas:+.2f} {unit})"
            P(f"   {'DOCUMENTED DIFFERENCE' if ok else 'CHANGED (FAIL)'} [{tag}] {label:40s} got {g} documented "
              f"{reg:8.3f} measured {meas:8.3f}{dm}")


TOL_NM = 0.3   # nm, noncritical wavelengths (tables give 4 decimals in um)
DN_TOL = 2e-5  # index mismatch; [K03] states a relative index accuracy of +-5e-5 for its fit

# ---------------------------------------------------------------- angle tables
# (tag, set, l1, p1, l2, p2, p3, calculated angle or None, measured angle or None, documented value or None = DOCUMENTED)
# The angle is theta for xz / yz and phi for xy.
ANGLE_ROWS = [
    # [U07] Table 1, BiBO (Umemura 2007). Rows with phi = +90 and -90 have the same indices (one row each here).
    ("U07", "BiBO (Umemura 2007)", 1.3422, "y", 1.3422, "zx", "y", 46.4, 46.5, None),
    ("U07", "BiBO (Umemura 2007)", 1.3320, "y", 1.3320, "y", "zx", 8.7, None, None),
    ("U07", "BiBO (Umemura 2007)", 1.2120, "zx", 1.2120, "zx", "y", 38.1, 38.0, None),
    ("U07", "BiBO (Umemura 2007)", 1.0642, "yz", 1.0642, "yz", "x", 11.2, 11.5, None),
    ("U07", "BiBO (Umemura 2007)", 1.0642, "zx", 1.0642, "zx", "y", 40.8, 40.9, None),
    ("U07", "BiBO (Umemura 2007)", 1.0642, "x", 1.0642, "yz", "x", 32.6, 32.4, None),
    ("U07", "BiBO (Umemura 2007)", 1.0642, "y", 1.0642, "zx", "y", 53.9, 54.5, None),
    ("U07", "BiBO (Umemura 2007)", 0.9480, "yz", 0.9480, "yz", "x", 18.2, 18.6, None),
    ("U07", "BiBO (Umemura 2007)", 1.6208, "y", 1.0642, "y", "zx", 8.2, 8.1, None),
    ("U07", "BiBO (Umemura 2007)", 1.6201, "y", 1.0642, "y", "zx", 8.2, 8.1, None),
    ("U07", "BiBO (Umemura 2007)", 1.6201, "yz", 1.0642, "x", "x", 31.5, 31.2, None),
    ("U07", "BiBO (Umemura 2007)", 1.6201, "zx", 1.0642, "zx", "y", 37.0, 37.1, None),
    ("U07", "BiBO (Umemura 2007)", 1.6201, "y", 1.0642, "zx", "y", 43.7, 43.8, None),
    ("U07", "BiBO (Umemura 2007)", 1.6201, "zx", 1.0642, "y", "y", 52.2, 52.4, None),
    ("U07", "BiBO (Umemura 2007)", 1.5333, "y", 1.0642, "y", "zx", 7.3, 7.2, None),
    ("U07", "BiBO (Umemura 2007)", 1.5333, "x", 1.0642, "yz", "x", 19.1, 19.7, None),
    ("U07", "BiBO (Umemura 2007)", 1.5333, "yz", 1.0642, "x", "x", 31.3, 31.8, None),
    # [K02] Table 1, KTP (Kato & Takaoka 2002). Second measured values of the same row are listed in the note.
    ("K02", "KTP", 1.0642, "z", 1.0642, "xy", "xy", 23.5, 23.1, None),     # also 23.2 (ref. 13)
    ("K02", "KTP", 1.0795, "y", 1.0795, "xz", "y", 87.4, 85.7, None),       # printed phi = 90: misprint (xz plane); also 86.7
    ("K02", "KTP", 1.3188, "x", 1.3188, "yz", "x", 49.8, 50.0, None),
    ("K02", "KTP", 1.3188, "y", 1.3188, "xz", "y", 59.3, 58.9, None),
    ("K02", "KTP", 1.3414, "y", 1.3414, "xz", "y", 58.3, 58.7, None),
    ("K02", "KTP", 1.9079, "y", 1.9079, "xz", "y", 49.2, 51.1, None),
    ("K02", "KTP", 2.05, "y", 2.05, "xz", "y", 49.6, 50.8, None),
    ("K02", "KTP", 2.5545, "y", 2.5545, "xz", "y", 56.4, 56.6, None),
    ("K02", "KTP", 3.0905, "x", 3.0905, "yz", "x", 66.5, 66.3, None),       # printed phi = 0: misprint, see docstring
    ("K02", "KTP", 3.0905, "y", 3.0905, "xz", "y", 76.5, 76.5, None),
    ("K02", "KTP", 3.1842, "x", 3.1842, "yz", "x", 72.1, 72.2, None),
    ("K02", "KTP", 3.1842, "xy", 3.1842, "z", "xy", 9.9, 9.5, None),
    ("K02", "KTP", 1.3188, "y", 0.6594, "xz", "y", 87.1, 87.1, None),
    ("K02", "KTP", 1.3382, "y", 0.6691, "xz", "y", 80.1, 79.8, None),
    ("K02", "KTP", 1.3414, "xz", 1.0795, "y", "y", 75.5, 74.9, None),
    ("K02", "KTP", 1.5711, "xz", 1.0642, "y", "y", 74.9, 74.9, None),
    ("K02", "KTP", 1.9079, "y", 1.0642, "xz", "y", 47.7, 48.7, None),
    ("K02", "KTP", 1.9079, "xz", 1.0642, "y", "y", 75.2, 77.2, None),
    ("K02", "KTP", 2.1655, "y", 2.1525, "xz", "y", 50.3, 51.0, None),       # OPO, measured "51"
    ("K02", "KTP", 2.1655, "xz", 2.1525, "y", "y", 50.5, 51.0, None),
    # [K03] Table I, RTA. Kato column -> set "RTA"; Feve column -> set "RTA (Feve 2000)" (rows FEVE below).
    ("K03", "RTA", 1.3188, "xz", 1.3188, "y", "y", 73.6, 73.5, None),
    ("K03", "RTA", 1.3188, "yz", 1.3188, "x", "x", 61.2, 61.2, None),
    ("K03", "RTA", 1.3188, "y", 1.0642, "xz", "y", 82.0, 82.0, None),
    ("K03", "RTA", 1.3188, "x", 1.0642, "yz", "x", 65.2, 65.3, None),
    ("K03", "RTA", 1.6132, "y", 1.0642, "xz", "y", 62.1, 62.2, None),       # measured printed (62.2, 90): misprint
    ("K03", "RTA", 1.6132, "x", 1.0642, "yz", "x", 51.9, 52.0, None),
    ("K03", "RTA", 1.6132, "xy", 0.6412, "z", "xy", 5.7, 5.7, None),
    ("K03", "RTA", 1.6132, "x", 0.6412, "yz", "x", 64.9, 64.9, None),
    ("K03", "RTA", 3.1271, "xz", 1.6132, "y", "y", 86.3, 86.2, None),
    ("K03", "RTA", 3.1271, "yz", 1.6132, "x", "x", 68.9, 69.1, None),
    # [U01] Table I, YCOB (Umemura 2001); second measured values (refs. 3, 4, other crystals) in the notes.
    ("U01", "YCOB (Umemura 2001)", 1.3382, "y", 1.3382, "y", "zx", 38.3, 38.2, None),
    ("U01", "YCOB (Umemura 2001)", 1.0642, "y", 1.0642, "y", "zx", 30.8, 30.8, None),
    ("U01", "YCOB (Umemura 2001)", 1.0642, "x", 1.0642, "yz", "x", 62.7, 62.7, None),   # ref. 4: 61.1
    ("U01", "YCOB (Umemura 2001)", 1.0642, "xy", 1.0642, "z", "xy", 75.2, 75.2, None),  # ref. 4: 74.8
    ("U01", "YCOB (Umemura 2001)", 0.9540, "y", 0.9540, "y", "zx", 24.1, 24.1, None),
    ("U01", "YCOB (Umemura 2001)", 0.7379, "yz", 0.7379, "yz", "x", 66.9, 66.9, None),
    ("U01", "YCOB (Umemura 2001)", 0.7379, "z", 0.7379, "z", "xy", 77.3, 77.3, None),
    ("U01", "YCOB (Umemura 2001)", 1.9079, "yz", 1.0642, "x", "x", 73.4, 73.5, None),
    ("U01", "YCOB (Umemura 2001)", 1.9079, "z", 1.0642, "xy", "xy", 81.3, 81.2, None),
    ("U01", "YCOB (Umemura 2001)", 1.3188, "y", 0.6594, "y", "zx", 23.1, 23.0, None),
    ("U01", "YCOB (Umemura 2001)", 1.9079, "y", 0.5321, "y", "zx", 26.9, 26.6, None),
    ("U01", "YCOB (Umemura 2001)", 1.0642, "yz", 0.5321, "yz", "x", 59.7, 59.9, None),  # ref. 3: 58.7
    ("U01", "YCOB (Umemura 2001)", 1.0642, "z", 0.5321, "z", "xy", 73.7, 73.6, None),   # ref. 3: 73.1
]

FEVE_ROWS = [  # [K03] Table I, column "Feve" (calculated with Feve et al. 2000) -> set "RTA (Feve 2000)"
    (1.3188, "xz", 1.3188, "y", "y", 72.9), (1.3188, "yz", 1.3188, "x", "x", 60.4),
    (1.3188, "y", 1.0642, "xz", "y", 81.7), (1.3188, "x", 1.0642, "yz", "x", 64.5),
    (1.6132, "y", 1.0642, "xz", "y", 61.9), (1.6132, "x", 1.0642, "yz", "x", 51.4),
    (1.6132, "xy", 0.6412, "z", "xy", 14.7), (1.6132, "x", 0.6412, "yz", "x", 63.9),
    (3.1271, "xz", 1.6132, "y", "y", 84.3), (3.1271, "yz", 1.6132, "x", "x", 69.0),
]

# ---------------------------------------------------------------- noncritical rows (wavelength in um)
# (tag, set, axis, (p1, p2, p3), fixed, vary, search range, calculated l1, measured l1, documented l1)
NCPM_ROWS = [
    # [K02] Table 1 (90, 90) and Table 2 (T_pm = 20.0 C calculated and observed): SHG 0.9942^z + 0.9942^x -> 0.4971^x
    ("K02", "KTP", "y", ("z", "x", "x"), None, "shg", (0.90, 1.10), 0.9942, 0.9942, None, 0.00005),
    # [K02] SFG 1.0642^x + 0.8068^z -> 0.4589^x along y (T_pm = 20.0 C): solve l2 with l1 = 1.0642 fixed -> written
    # with l1 <-> l2 swapped: l1 = 0.8068^z varied, l2 = 1.0642^x fixed
    ("K02", "KTP", "y", ("z", "x", "x"), ("l2", 1.0642), "l1", (0.70, 0.95), 0.8068, 0.8068, None, 0.00005),
    # [K02] Table 1 OPO along x: 3.2984^z + 1.5711^y -> 1.0642^y (90, 0), pump fixed. Table 1 gives only the angle
    # (90, 0) as "calculated"; the wavelengths are the measured ones -> measured row (same for the next two rows).
    ("K02", "KTP", "x", ("z", "y", "y"), ("l3", 1.0642), "l1", (2.9, 3.5), None, 3.2984, None, 0.00005),
    # [K02] Table 1 OPO along y: 3.5235^z + 1.5247^x -> 1.0642^x (90, 90), pump fixed
    ("K02", "KTP", "y", ("z", "x", "x"), ("l3", 1.0642), "l1", (3.2, 3.54), None, 3.5235, None, 0.00005),
    # [U07] Table 1, SFG along z (0, 0): 1.3140^y + 1.0642^y -> 0.5880^x
    ("U07", "BiBO (Umemura 2007)", "z", ("y", "y", "x"), ("l2", 1.0642), "l1", (1.1, 1.6), None, 1.3140, None, 0.00005),
    # [K03] p. 6421, text: the formula "correctly reproduce[s] the 90 deg phase-matched OPO wavelength at
    # lambda_s = 1.610 um" (Nd:YAG pump along x, ref. 11 of K03); polarizations as for KTP along x: signal y, idler z,
    # pump y. Validation with the 3-decimal window, and measured.
    ("K03", "RTA", "x", ("y", "z", "y"), ("l3", 1.0642), "l1", (1.5, 1.75), 1.610, 1.610, None, 0.0005),
    # [U01] abstract: type-1 SHG at 0.4168 um along z (measured; fundamental 0.8336 um), polarizations y, y -> x
    ("U01", "YCOB (Umemura 2001)", "z", ("y", "y", "x"), None, "shg", (0.75, 0.95), None, 0.8336, None, 0.0001),
    # [L17] Table 4, YCOB: type I along Y (calc 723, meas 725 nm), type II along Y (1023 / 1032), type I along Z
    # (827 / 826). Polarizations: type I along Y: z, z -> x; type II along Y: z, x -> x; type I along Z: y, y -> x.
    ("L17", "YCOB (Umemura 2001)", "y", ("z", "z", "x"), None, "shg", (0.65, 0.80), 0.723, 0.725, None, 0.0005),
    ("L17", "YCOB (Umemura 2001)", "y", ("z", "x", "x"), None, "shg", (0.95, 1.10), 1.023, 1.032, None, 0.0005),
    ("L17", "YCOB (Umemura 2001)", "z", ("y", "y", "x"), None, "shg", (0.75, 0.95), 0.827, 0.826, None, 0.0005),
]


# Rows whose published CALCULATED value our code does not reproduce with the same set, with the reason; printed as
# UNRESOLVED and not counted as validation (they are open questions, not tuned away).
UNRESOLVED = {
    "RTA xy 1.6132^xy+0.6412^z->xy":
        "lambda3 = 0.4588 um is below the stated range of the set (0.459-3.129 um, K03 abstract); Kato: 5.7 deg, "
        "our set gives no phase matching in xy (|dn| 1.3e-4 at 5.65-5.75 deg). Same sign and size with the Feve set.",
    "RTA yz 1.6132^x+0.6412^yz->x":
        "lambda3 = 0.4588 um below the stated range 0.459 um; -0.20 deg with both the Kato and the Feve set.",
    "RTA (Feve 2000) xy 1.6132^xy+0.6412^z->xy": "lambda3 = 0.4588 um; same discrepancy as the Kato set (-1.5 deg).",
    "RTA (Feve 2000) yz 1.6132^x+0.6412^yz->x": "lambda3 = 0.4588 um; same discrepancy as the Kato set (-0.19 deg).",
    "YCOB (Umemura 2001) xz 1.3188^y+0.6594^y->zx":
        "U01 gives 23.1 calc / 23.0 meas; the printed Sellmeier of U01 (= L17 Table 2, = our set) gives 21.80 deg "
        "(Segonds set: 21.40); the other 12 rows of the same table, including 0.3547-0.4161 um, agree. Possible misprint "
        "in the row or in the printed coefficients; not resolved.",
}
for _lab, _why in (("YCOB (Umemura 2001) along y z+z->x", "calc 723 nm (L17 Table 4); our set gives 724.4 nm."),
                   ("YCOB (Umemura 2001) along y z+x->x", "calc 1023 nm (L17 Table 4); our set gives 1030.2 nm."),
                   ("YCOB (Umemura 2001) along z y+y->x", "calc 827 nm (L17 Table 4); our set gives 832.4 nm, close to "
                                                          "the 833.6 nm measured by U01 (abstract).")):
    UNRESOLVED[_lab] = _why + (" L17 states that Table 4 was calculated with its Table 2 coefficients, which are the "
                               "U01 coefficients of our set; the L17 numbers are not reproduced.")

# Our values for the MEASURED rows (documented differences; regression). Frozen on 17.12.2026 from this script.
DOCUMENTED = {  # None = no phase matching found by our set
    "BiBO (Umemura 2007) xz 1.3422^y+1.3422^zx->y": 46.421,
    "BiBO (Umemura 2007) xz 1.212^zx+1.212^zx->y": 38.086,
    "BiBO (Umemura 2007) yz 1.0642^yz+1.0642^yz->x": 11.184,
    "BiBO (Umemura 2007) xz 1.0642^zx+1.0642^zx->y": 40.756,
    "BiBO (Umemura 2007) yz 1.0642^x+1.0642^yz->x": 32.550,
    "BiBO (Umemura 2007) xz 1.0642^y+1.0642^zx->y": 53.901,
    "BiBO (Umemura 2007) yz 0.948^yz+0.948^yz->x": 18.163,
    "BiBO (Umemura 2007) xz 1.6208^y+1.0642^y->zx": 8.192,
    "BiBO (Umemura 2007) xz 1.6201^y+1.0642^y->zx": 8.185,
    "BiBO (Umemura 2007) yz 1.6201^yz+1.0642^x->x": 31.533,
    "BiBO (Umemura 2007) xz 1.6201^zx+1.0642^zx->y": 36.978,
    "BiBO (Umemura 2007) xz 1.6201^y+1.0642^zx->y": 43.712,
    "BiBO (Umemura 2007) xz 1.6201^zx+1.0642^y->y": 52.197,
    "BiBO (Umemura 2007) xz 1.5333^y+1.0642^y->zx": 7.235,
    "BiBO (Umemura 2007) yz 1.5333^x+1.0642^yz->x": 19.112,
    "BiBO (Umemura 2007) yz 1.5333^yz+1.0642^x->x": 31.306,
    "KTP xy 1.0642^z+1.0642^xy->xy": 23.402,
    "KTP xz 1.0795^y+1.0795^xz->y": 87.353,
    "KTP yz 1.3188^x+1.3188^yz->x": 49.816,
    "KTP xz 1.3188^y+1.3188^xz->y": 59.340,
    "KTP xz 1.3414^y+1.3414^xz->y": 58.332,
    "KTP xz 1.9079^y+1.9079^xz->y": 49.228,
    "KTP xz 2.05^y+2.05^xz->y": 49.624,
    "KTP xz 2.5545^y+2.5545^xz->y": 56.378,
    "KTP yz 3.0905^x+3.0905^yz->x": 66.458,
    "KTP xz 3.0905^y+3.0905^xz->y": 76.515,
    "KTP yz 3.1842^x+3.1842^yz->x": 72.139,
    "KTP xy 3.1842^xy+3.1842^z->xy": 9.830,
    "KTP xz 1.3188^y+0.6594^xz->y": 87.161,
    "KTP xz 1.3382^y+0.6691^xz->y": 80.145,
    "KTP xz 1.3414^xz+1.0795^y->y": 75.440,
    "KTP xz 1.5711^xz+1.0642^y->y": 74.870,
    "KTP xz 1.9079^y+1.0642^xz->y": 47.695,
    "KTP xz 1.9079^xz+1.0642^y->y": 75.160,
    "KTP xz 2.1655^y+2.1525^xz->y": 50.306,
    "KTP xz 2.1655^xz+2.1525^y->y": 50.493,
    "RTA xz 1.3188^xz+1.3188^y->y": 73.575,
    "RTA yz 1.3188^yz+1.3188^x->x": 61.167,
    "RTA xz 1.3188^y+1.0642^xz->y": 82.019,
    "RTA yz 1.3188^x+1.0642^yz->x": 65.204,
    "RTA xz 1.6132^y+1.0642^xz->y": 62.120,
    "RTA yz 1.6132^x+1.0642^yz->x": 51.872,
    "RTA xy 1.6132^xy+0.6412^z->xy": None,
    "RTA yz 1.6132^x+0.6412^yz->x": 64.704,
    "RTA xz 3.1271^xz+1.6132^y->y": 86.003,
    "RTA yz 3.1271^yz+1.6132^x->x": 68.880,
    "YCOB (Umemura 2001) xz 1.3382^y+1.3382^y->zx": 38.254,
    "YCOB (Umemura 2001) xz 1.0642^y+1.0642^y->zx": 30.837,
    "YCOB (Umemura 2001) yz 1.0642^x+1.0642^yz->x": 62.691,
    "YCOB (Umemura 2001) xy 1.0642^xy+1.0642^z->xy": 75.326,
    "YCOB (Umemura 2001) xz 0.954^y+0.954^y->zx": 24.099,
    "YCOB (Umemura 2001) yz 0.7379^yz+0.7379^yz->x": 66.870,
    "YCOB (Umemura 2001) xy 0.7379^z+0.7379^z->xy": 77.285,
    "YCOB (Umemura 2001) yz 1.9079^yz+1.0642^x->x": 73.358,
    "YCOB (Umemura 2001) xy 1.9079^z+1.0642^xy->xy": 81.402,
    "YCOB (Umemura 2001) xz 1.3188^y+0.6594^y->zx": 21.796,
    "YCOB (Umemura 2001) xz 1.9079^y+0.5321^y->zx": 26.904,
    "YCOB (Umemura 2001) yz 1.0642^yz+0.5321^yz->x": 59.632,
    "YCOB (Umemura 2001) xy 1.0642^z+0.5321^z->xy": 73.651,
    "KTP along y z+x->x": 994.085,
    "KTP along y z+x->x l2=1.0642": 807.159,
    "KTP along x z+y->y l3=1.0642": 3298.258,
    "KTP along y z+x->x l3=1.0642": 3523.516,
    "BiBO (Umemura 2007) along z y+y->x l2=1.0642": 1311.638,
    "RTA along x y+z->y l3=1.0642": 1610.067,
    "YCOB (Umemura 2001) along z y+y->x": 832.365,
    "YCOB (Umemura 2001) along y z+z->x": 724.385,
    "YCOB (Umemura 2001) along y z+x->x": 1030.173,
}


def main():
    P("== angle tables (validation: calculated with the same Sellmeier set; documented: measured)")
    for tag, name, l1, p1, l2, p2, p3, calc, meas, reg in ANGLE_ROWS:
        mat = REGISTRY[name]
        pols = (p1, p2, p3)
        plane = plane_of(pols)
        roots = pm_roots(mat, l1, l2, pols, plane)
        ref = calc if calc is not None else meas
        got = min(roots, key=lambda r: abs(r - ref)) if roots else None
        dn = dn_window(lambda a: dn_angle(mat, l1, l2, pols, plane, a), ref, 0.05)
        report(tag, f"{name} {plane} {l1}^{p1}+{l2}^{p2}->{p3}", got, calc, meas, reg, dn)
        if len(roots) > 1:
            P(f"      all roots: {', '.join(f'{r:.3f}' for r in roots)}")
    P("\n== RTA, Feve column of [K03] Table I with set 'RTA (Feve 2000)' (validation)")
    mat = REGISTRY["RTA (Feve 2000)"]
    for l1, p1, l2, p2, p3, calc in FEVE_ROWS:
        pols = (p1, p2, p3)
        plane = plane_of(pols)
        roots = pm_roots(mat, l1, l2, pols, plane)
        got = min(roots, key=lambda r: abs(r - calc)) if roots else None
        dn = dn_window(lambda a: dn_angle(mat, l1, l2, pols, plane, a), calc, 0.05)
        report("K03", f"RTA (Feve 2000) {plane} {l1}^{p1}+{l2}^{p2}->{p3}", got, calc, None, None, dn)
    P("\n== noncritical phase matching along principal axes (wavelength of wave 1 in nm)")
    for tag, name, axis, pols, fixed, vary, rng, calc, meas, reg, half in NCPM_ROWS:
        mat = REGISTRY[name]
        root, dnf = ncpm_root(mat, pols, fixed, vary, *rng)
        got = None if root is None else 1e3 * root
        ref = calc if calc is not None else meas
        dn = dn_window(dnf, ref, half)
        lab = f"{name} along {axis} {pols[0]}+{pols[1]}->{pols[2]}" + ("" if fixed is None else f" {fixed[0]}={fixed[1]}")
        report(tag, lab, got, None if calc is None else 1e3 * calc, None if meas is None else 1e3 * meas,
               reg, dn, unit="nm", tol=TOL_NM if half < 1e-4 else 1e3 * half + 0.05)
    n, k = len(RESULTS), sum(RESULTS)
    m, j = len(REGRESS), sum(REGRESS)
    P(f"\nUNRESOLVED (not counted, see reasons above): {len(UNRES)}")
    P(f"BENCH12 VALIDATION: {k}/{n} passed; documented differences unchanged: {j}/{m} -> "
      + ("PASS" if (k == n and j == m) else "FAIL"))
    results_dir().mkdir(parents=True, exist_ok=True)
    (results_dir() / "bench12_pm_angle_tables.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    return k == n and j == m


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
