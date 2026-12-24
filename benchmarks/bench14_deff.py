"""Bench 14: effective nonlinearity d_eff (t1cat.optics.deff: projection of the d tensor on the D or E vectors of the
eigenmodes) against published values and closed-form expressions.

Published references (values typed in below; read from the published papers):
  * [S97] Shoji et al., J. Opt. Soc. Am. B 14, 2268 (1997), doi:10.1364/JOSAB.14.002268, p. 2283: "The d_eff value
          calculated from our d15 and d24 values measured at 1.064 um is 3.4 pm/V" (type II SHG of 1.064 um in KTP,
          xy plane, at their observed phase-matching angle 24.4 deg, p. 2282). Tensor: Shoji Table (1.064 um column)
          d31 = 3.7, d32 = 2.2, d15 = 3.7, d24 = 1.9 pm/V in Shoji's axis labels, i.e. x and y exchanged relative to the
          convention of t1cat (n_x < n_y < n_z, d31 < d32); t1cat.materials.D_SHOJI97_KTP holds the exchanged values.
          VALIDATION (tol 0.05 pm/V, the rounding of 3.4).
  * [P05] Pack et al., J. Opt. Soc. Am. B 22, 417 (2005), doi:10.1364/JOSAB.22.000417, Sec. 6, Eqs. (13)-(14):
          type I SHG in YCOB, d_eff = d_xyy cos(theta+rho) cos(phi) - d_zyy sin(theta+rho) in the xz plane and
          d_eff = d_xzz sin(phi+rho) in the xy plane. With rho = 0 (D vectors) these must equal t1cat.deff for the
          YCOB tensor of t1cat (Pack 2005 Tables 3-4). VALIDATION of the projection and of the octant signs (1e-6).
  * [P05/Aka] Pack 2005, Sec. 6B, quoting Aka et al. (measured, type I SHG of 1.064 um, other crystals):
          d_eff = 0.78 (theta 31.7, phi 0), 1.35 (31.7, 180), 0.39 (90, 35.3), 1.82 (114, 145) pm/V. Pack states that
          these are 35-50 % larger than computed from his tensor; therefore only the ORDER of the four values (the octant
          asymmetry phi = 0 vs 180 deg and the largest value off the principal planes) is checked (CROSS-CHECK); the
          ratios are printed. Secondary source: the Aka et al. paper on YCOB is not in references/.
          The off-plane direction (114, 145) is not phase-matched for type I SHG of 1.064 um with our YCOB indices
          (|dn| = 2.5e-3 there), so Aka's frame or indices differ; it is printed but not used.

Run: python benchmarks/bench14_deff.py   (a few seconds)
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from t1cat.materials import REGISTRY, D_SHOJI97_KTP
from t1cat.optics import direction, deff, omega_of, k_mode
from t1cat.paths import results_dir
from bench13_gvm_dispersion import mode_of  # noqa: E402

RESULTS, CROSS, OUT = [], [], []


def P(s=""):
    print(s); OUT.append(s)


def check(lst, label, got, ref, tol, unit=""):
    ok = abs(got - ref) <= tol
    lst.append(ok)
    P(f"{'PASS' if ok else 'FAIL'}  {label:62s} got {got:+9.4f} ref {ref:+9.4f} diff {got - ref:+.2e} {unit} (tol {tol:g})")
    return ok


def shoji_ktp():
    P("== [S97] KTP type II SHG 1.064 um, xy plane, phi = 24.4 deg, Shoji tensor (VALIDATION)")
    mat = replace(REGISTRY["KTP"], d=D_SHOJI97_KTP)
    lf, lsh = 1.0642, 0.5321
    s = direction(90.0, 24.4)
    m_z = mode_of(mat, lf, s, "z")                   # fundamental polarized along z (normal to xy)
    m_xy = "s" if m_z == "f" else "f"                # fundamental polarized in the plane
    m_sh = "s" if mode_of(mat, lsh, s, "z") == "f" else "f"   # SH in the plane
    d_D = abs(deff(mat, lsh, lf, lf, s, m_sh, m_z, m_xy))
    d_E = abs(deff(mat, lsh, lf, lf, s, m_sh, m_z, m_xy, use_E=True))
    check(RESULTS, "KTP |d_eff| (D vectors) vs Shoji 3.4", d_D, 3.4, 0.05, "pm/V")
    P(f"      with E vectors: {d_E:.4f} pm/V; with the Pack 2004 tensor of set 'KTP': "
      f"{abs(deff(REGISTRY['KTP'], lsh, lf, lf, s, m_sh, m_z, m_xy)):.4f} pm/V")


def pack_closed_form():
    P("\n== [P05] Eqs. (13)-(14), YCOB type I SHG, closed form with rho = 0 vs t1cat.deff with D vectors (VALIDATION)")
    mat = REGISTRY["YCOB"]
    d = mat.d
    d_xyy, d_zyy, d_xzz = d[0, 1, 1], d[2, 1, 1], d[0, 2, 2]
    lf, lsh = 1.0642, 0.5321
    for th, ph in ((31.7, 0.0), (31.7, 180.0), (20.0, 0.0), (60.0, 180.0)):   # xz plane: fundamental y, SH in plane
        s = direction(th, ph)
        mf = mode_of(mat, lf, s, "y")
        msh = "s" if mode_of(mat, lsh, s, "y") == "f" else "f"
        got = deff(mat, lsh, lf, lf, s, msh, mf, mf)
        t = np.radians(th)
        ref = d_xyy * np.cos(t) * np.cos(np.radians(ph)) - d_zyy * np.sin(t)
        check(RESULTS, f"YCOB xz (theta {th}, phi {ph}): |d_eff| t1cat vs Eq. (13)", abs(got), abs(ref), 1e-6, "pm/V")
    for ph in (35.3, 75.0, 120.0):                                          # xy plane: fundamental z, SH in plane
        s = direction(90.0, ph)
        mf = mode_of(mat, lf, s, "z")
        msh = "s" if mode_of(mat, lsh, s, "z") == "f" else "f"
        got = deff(mat, lsh, lf, lf, s, msh, mf, mf)
        ref = d_xzz * np.sin(np.radians(ph))
        check(RESULTS, f"YCOB xy (phi {ph}): |d_eff| t1cat vs Eq. (14)", abs(got), abs(ref), 1e-6, "pm/V")


def aka_order():
    P("\n== [P05/Aka] measured YCOB d_eff (type I SHG 1.064 um): order of the four values (CROSS-CHECK)")
    mat = REGISTRY["YCOB"]
    lf, lsh = 1.0642, 0.5321
    meas = {(31.7, 0.0): 0.78, (31.7, 180.0): 1.35, (90.0, 35.3): 0.39, (114.0, 145.0): 1.82}
    ours = {}
    for (th, ph), m in meas.items():
        s = direction(th, ph)
        # type I: both fundamentals in one eigenmode, SH in the other; take the assignment that phase-matches best here
        best = None
        for mf, msh in (("s", "f"), ("f", "s")):
            dk = k_mode(mat, omega_of(lsh), s, msh) - 2 * k_mode(mat, omega_of(lf), s, mf)
            dn = dk * lsh * 1e-6 / (2 * np.pi)
            if best is None or abs(dn) < abs(best[2]):
                best = (mf, msh, dn)
        mf, msh, dn = best
        ours[(th, ph)] = abs(deff(mat, lsh, lf, lf, s, msh, mf, mf))
        P(f"      ({th:5.1f}, {ph:5.1f}): t1cat |d_eff| {ours[(th, ph)]:.3f} pm/V (modes {mf}{mf}->{msh}, |dn| at this "
          f"direction {abs(dn):.1e}); Aka {m:.2f}; ratio Aka/t1cat {m / ours[(th, ph)]:.2f}")
    # (114, 145) is not a phase-matching direction of type I SHG of 1.064 um for our YCOB indices (|dn| 2.5e-3, and the
    # same at all its symmetry images): Aka's axis labels or indices differ (Pack 2005 also notes differing octant
    # conventions in the literature). It is printed above but left out of the order check.
    excluded = [(114.0, 145.0)]
    P(f"      left out of the order check: {excluded} (not phase-matched with our indices; see comment in the code)")
    meas = {k: v for k, v in meas.items() if k not in excluded}
    ours = {k: v for k, v in ours.items() if k not in excluded}
    order_meas = sorted(meas, key=meas.get)
    order_ours = sorted(ours, key=ours.get)
    ok = order_meas == order_ours
    CROSS.append(ok)
    P(f"{'PASS' if ok else 'FAIL'}  order of |d_eff| (smallest -> largest): Aka {order_meas}; t1cat {order_ours}")
    ok2 = ours[(31.7, 180.0)] > ours[(31.7, 0.0)]
    CROSS.append(ok2)
    P(f"{'PASS' if ok2 else 'FAIL'}  octant asymmetry: |d_eff|(31.7, 180) > |d_eff|(31.7, 0)  "
      f"({ours[(31.7, 180.0)]:.3f} vs {ours[(31.7, 0.0)]:.3f}; Aka 1.35 vs 0.78)")


def main():
    shoji_ktp()
    pack_closed_form()
    aka_order()
    n, k = len(RESULTS), sum(RESULTS)
    c, cc = len(CROSS), sum(CROSS)
    ok = k == n and cc == c
    P(f"\nBENCH14 VALIDATION: {k}/{n}; CROSS-CHECKS: {cc}/{c} -> " + ("PASS" if ok else "FAIL"))
    results_dir().mkdir(parents=True, exist_ok=True)
    (results_dir() / "bench14_deff.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
