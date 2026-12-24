"""PASS/FAIL check of every row of Tables S1 and S2 of the paper (validation against published results).

Published references (reference values are typed in below, next to each check):
  * Kim, Lee, Lee, Appl. Sci. 11, 565 (2021), doi:10.3390/app11020565, Tables 2-3: degenerate EPM in the five
    KTP isomorphs, each with Kim's Sellmeier set (see bench04 for the list);
  * Jin et al., Quantum Eng. 2, e38 (2020), doi:10.1002/que2.38, Tables III-IV: LBO and YCOB GVM points;
  * Kato, IEEE J. Quantum Electron. 30, 881 (1994), Table I: measured SHG angles of KTA;
  * Cheng et al., Appl. Phys. Lett. 63, 2618 (1993): measured type-II SHG angle of CTA at 1.32 um;
  * Mikami, Okamoto, Kato, J. Appl. Phys. 109, 023108 (2011), Table I: SHG angles and NCPM wavelengths of CTA.
  * Lin, Montgomery, Kato, Opt. Commun. 80, 159 (1990), doi:10.1016/0030-4018(90)90379-8: LBO type-I SHG of 1.064 um
    in xy, phi = 11.8 deg calculated (p. 159) and measured at room temperature (p. 162);
  * Shoji et al., J. Opt. Soc. Am. B 14, 2268 (1997), Sec. on KTP: observed type-II phase-matching angle 24.4 deg.

Run:  python benchmarks/check_table2.py          (about 2 min; prints one line per check and a summary)
      python -m pytest benchmarks/check_table2.py

Each check computes the value with t1cat and compares it with the published reference value within a stated
tolerance (VALIDATION rows). Rows where the paper reports a known difference from the published value (LBO yz GVM2 of
Jin 2020, SHG angles measured on other crystals, the KTA cutoff) are not validation: they compare the code with its own
documented value, so that a change of the code is detected. They are printed as DOCUMENTED DIFFERENCE and counted
separately; the summary gives the validation count alone. All SHG angles measured on crystals other than the source
of the Sellmeier set (LBO, KTP, KTA, Cheng's CTA) are documented differences.
The slower consistency benchmarks (bench01 BiBO, bench08 2D vs 1D solver, bench09 purity) are run as separate
scripts by run_all_benchmarks.py.
"""
import sys
from pathlib import Path
import numpy as np
from dataclasses import replace
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import REGISTRY
from t1cat.gvm import (degenerate_sym_gvm, degenerate_gvm_loci, degenerate_gvm_loci_path, degenerate_sym_gvm_path,
                       nondegenerate_gvm, delta_k, INTERACTIONS)
from t1cat.optics import direction, deff

RESULTS = []      # validation against published values
REGRESS = []      # documented differences (code against its own documented value)


def check(label, got, ref, tol, note=""):
    ok = got is not None and abs(got - ref) <= tol
    RESULTS.append(ok)
    g = "none" if got is None else f"{got:.3f}"
    print(f"{'PASS' if ok else 'FAIL'}  {label:58s} got {g:>9s}  ref {ref:>9.3f}  tol {tol:g}  {note}")
    return ok


def documented(label, got, ref, tol, note=""):
    """Row with a documented difference from the literature: regression test only (not counted as validation)."""
    ok = got is not None and abs(got - ref) <= tol
    REGRESS.append(ok)
    g = "none" if got is None else f"{got:.3f}"
    print(f"{'DOCUMENTED DIFFERENCE' if ok else 'CHANGED (FAIL)'}  {label:46s} got {g:>9s}  documented {ref:>9.3f}  {note}")
    return ok


def info(label, text):
    print(f"INFO  {label:58s} {text}")


# ---------------------------------------------------------------- Kim et al. 2021: degenerate EPM (type II, fsf)
# (registry name, Kim's set) : phi=0 (lp nm, theta, deff), phi=90 (lp nm, theta)
KIM = {"KTP": ((952.19, 49.2, 2.80), (941.9, 40.3)),
       "RTP (Guillien 2003)": ((964.98, 52.8, 3.17), (950.3, 42.7)),
       "RTA": ((1035.27, 53.9, 3.17), (1023.4, 45.1)),
       "KTA": ((1051.4, 48.1, 2.71), (1032.0, 42.3)),
       "CTA (Feve 2000)": ((1034.0, 69.4, 3.18), (1026.1, 47.3))}


def epm(mat, phi):
    rows = degenerate_sym_gvm(mat, INTERACTIONS["II_fsf"], phi, theta_grid=np.arange(0.5, 90.0, 0.25))
    return rows[0] if rows else None


def test_kim2021():
    ok = True
    for name, (r0, r90) in KIM.items():
        mat = REGISTRY[name]
        for phi, ref in ((0, r0), (90, r90)):
            r = epm(mat, phi)
            lp = None if r is None else 1e3 * r["lp"]
            th = None if r is None else r["theta"]
            ok &= check(f"Kim 2021 EPM {name} phi={phi}: pump (nm)", lp, ref[0], 0.1)
            ok &= check(f"Kim 2021 EPM {name} phi={phi}: theta (deg)", th, ref[1], 0.06)
            if phi == 0 and r is not None:
                d = abs(deff(mat, r["lp"], 2 * r["lp"], 2 * r["lp"], direction(r["theta"], 0), "f", "s", "f"))
                # KTP: we use d31 = 2.10 pm/V (Pack 2004); Kim printed 2.01 -> d_eff 2.84 vs 2.80
                ok &= check(f"Kim 2021 EPM {name} phi=0: |d_eff| (pm/V)", d, ref[2], 0.05 if name != "KTP" else 0.06)
    assert ok


# ---------------------------------------------------------------- Jin et al. 2020: LBO and YCOB
def test_jin2020_lbo():
    lbo, fsf = REGISTRY["LBO"], INTERACTIONS["II_fsf"]
    ok = True
    r = degenerate_sym_gvm(lbo, fsf, 0, theta_grid=np.arange(0.25, 90.0, 0.25))[0]       # xz GVM3
    ok &= check("Jin 2020 LBO xz GVM3: pump (nm)", 1e3 * r["lp"], 647.0, 1.6)
    ok &= check("Jin 2020 LBO xz GVM3: theta (deg)", r["theta"], 4.7, 0.5)
    r = degenerate_gvm_loci(lbo, fsf, 90, "g_s", theta_grid=np.arange(0.25, 90.0, 0.25))[0]  # yz GVM1
    ok &= check("Jin 2020 LBO yz GVM1: pump (nm)", 1e3 * r["lp"], 491.0, 1.6)
    ok &= check("Jin 2020 LBO yz GVM1: theta (deg)", r["theta"], 31.8, 0.5)
    for li, lp_ref, th_ref in ((1.550, 515.0, 22.0), (1.310, 516.0, 16.0)):                # xz, idler fixed
        rr = nondegenerate_gvm(lbo, fsf, 0, li, "i", "g_s", np.arange(0.40, 0.62, 0.0025))
        r = rr[0] if rr else None
        ok &= check(f"Jin 2020 LBO xz idler {1e3*li:.0f} nm: pump (nm)", None if r is None else 1e3 * r["lp"], lp_ref, 1.6)
        ok &= check(f"Jin 2020 LBO xz idler {1e3*li:.0f} nm: theta (deg)", None if r is None else r["theta"], th_ref, 0.5)
    # documented difference (Table S1): yz GVM2, Jin 864 nm / 33.9 deg, ours 885.3 / 37.47 (IR Sellmeier terms)
    r = degenerate_gvm_loci(lbo, fsf, 90, "g_i", theta_grid=np.arange(0.25, 90.0, 0.25))[0]
    ok &= documented("Jin 2020 LBO yz GVM2: pump (nm)", 1e3 * r["lp"], 885.3, 0.1, "Jin: 864")
    ok &= documented("Jin 2020 LBO yz GVM2: theta (deg)", r["theta"], 37.47, 0.01, "Jin: 33.9")
    assert ok


def test_jin2020_ycob_umemura():
    """Jin's YCOB points with Umemura et al. 2001 (stated range 0.355-1.908 um). The GVM1 and GVM3 points have
    daughters at 1.28 and 1.68 um (inside the range); GVM2 (xy) and yz GVM2 need 2.41 and 2.49 um, i.e. an
    extrapolation of the set, exactly as in Jin 2020. All four are checked; the extrapolated ones are labelled."""
    stated = REGISTRY["YCOB (Umemura 2001)"]
    # extend the formulas to 2.6 um ONLY for this comparison (Jin 2020 did the same); the atlas uses <= 1.908 um
    mat = replace(stated, sx=replace(stated.sx, lmax=2.6), sy=replace(stated.sy, lmax=2.6), sz=replace(stated.sz, lmax=2.6))
    fsf = INTERACTIONS["II_fsf"]
    xy = lambda t: direction(90.0, t)
    yz = lambda t: direction(t, 90.0)
    ok = True
    cases = [("xy GVM1", xy, "g_s", 638.0, 55.2), ("xy GVM3", xy, "g_sym", 842.0, 47.1),
             ("xy GVM2", xy, "g_i", 1205.0, 60.5), ("yz GVM2", yz, "g_i", 1244.0, 17.1)]
    for lab, dirfun, which, lp_ref, a_ref in cases:
        grid = np.arange(0.25, 90.0, 0.25)
        if which == "g_sym":
            rows = degenerate_sym_gvm_path(mat, fsf, dirfun, theta_grid=grid)
        else:
            rows = [r for r in degenerate_gvm_loci_path(mat, fsf, dirfun, which=which, theta_grid=grid) if r["lp"]]
        r = rows[0] if rows else None
        lp = None if r is None else r["lp"]
        inside = lp is not None and 2 * lp <= stated.lmax
        tag = "in range" if inside else f"EXTRAPOLATED: daughters {2*lp:.2f} um > {stated.lmax} um" if lp else ""
        ok &= check(f"Jin 2020 YCOB (Umemura 2001) {lab}: pump (nm)", None if lp is None else 1e3 * lp, lp_ref, 0.6, tag)
        ok &= check(f"Jin 2020 YCOB (Umemura 2001) {lab}: angle (deg)", None if r is None else r["t"], a_ref, 0.05, tag)
    assert ok


# ---------------------------------------------------------------- SHG phase-matching angles
def pm_angle(mat, lf, inter, plane):
    s_of = {"xy": lambda a: direction(90.0, a), "xz": lambda a: direction(a, 0.0), "yz": lambda a: direction(a, 90.0)}[plane]
    f = lambda a: delta_k(mat, lf / 2, lf, s_of(a), INTERACTIONS[inter])
    g = np.linspace(1e-3, 90 - 1e-3, 600)
    v = [f(a) for a in g]
    for j in range(len(g) - 1):
        if np.sign(v[j]) != np.sign(v[j + 1]):
            return brentq(f, g[j], g[j + 1], xtol=1e-10)
    return None


def ncpm_wavelength(mat, inter, axis_dir, lo, hi):
    f = lambda lf: delta_k(mat, lf / 2, lf, axis_dir, INTERACTIONS[inter])
    g = np.linspace(lo, hi, 400)
    v = [f(x) for x in g]
    return [brentq(f, g[j], g[j + 1]) for j in range(len(g) - 1) if np.sign(v[j]) != np.sign(v[j + 1])]


def test_shg():
    ok = True
    # LBO, Lin 1990 (other crystal, Beijing growth): measured and calculated 11.8 deg (Chen's crystal: 12.5 deg)
    ok &= documented("SHG LBO type I xy 1.0642 um (Lin 1990 crystal): phi", pm_angle(REGISTRY["LBO"], 1.0642, "I_fss", "xy"), 11.60, 0.01, "Lin: 11.8")
    # KTP, Shoji 1997 (other crystal): observed 24.4 deg; 1 deg corresponds to ~1e-4 in n_y(0.532 um)
    ok &= documented("SHG KTP type II xy 1.0642 um (Shoji 1997 crystal): phi", pm_angle(REGISTRY["KTP"], 1.0642, "II_fsf", "xy"), 23.40, 0.01, "Shoji: 24.4")
    # KTA, Kato 1994 (other crystal): documented differences of the Feve and Fenimore sets
    ok &= documented("SHG KTA type II xz 1.3188 um (Feve): theta", pm_angle(REGISTRY["KTA"], 1.3188, "II_fsf", "xz"), 63.50, 0.01, "Kato 1994: 64.2")
    ok &= documented("SHG KTA type II xz 1.3188 um (Fenimore): theta", pm_angle(REGISTRY["KTA (Fenimore 1995)"], 1.3188, "II_fsf", "xz"), 62.92, 0.01, "Kato 1994: 64.2")
    a = pm_angle(REGISTRY["KTA"], 1.0642, "II_fsf", "xy")
    REGRESS.append(a is None)
    print(f"{'DOCUMENTED DIFFERENCE' if a is None else 'CHANGED (FAIL)'}  {'SHG KTA type II xy 1.0642 um (Feve): no PM':46s} got {a}  (Kato 1994: 57.8, other crystal)")
    ok &= a is None
    nc = ncpm_wavelength(REGISTRY["KTA"], "II_fsf", direction(90.0, 90.0), 1.0, 1.2)
    ok &= documented("KTA (Feve) xy SHG cutoff = NCPM along y (um)", nc[0] if nc else None, 1.076, 0.001)
    # CTA: Cheng 1993 (other crystal) and Mikami 2011 Table I (same data set as the main CTA set)
    ok &= documented("SHG CTA type II xy 1.32 um (Cheng 1993 crystal): phi", pm_angle(REGISTRY["CTA"], 1.32, "II_fsf", "xy"), 65.59, 0.01, "Cheng: 64.5")
    ok &= check("SHG CTA type II xy 1.3188 um vs Mikami 2011: phi", pm_angle(REGISTRY["CTA"], 1.3188, "II_fsf", "xy"), 66.2, 0.25)
    ok &= check("SHG CTA type II yz 1.3188 um vs Mikami 2011: theta", pm_angle(REGISTRY["CTA"], 1.3188, "II_fsf", "yz"), 77.4, 0.25)
    nc = ncpm_wavelength(REGISTRY["CTA"], "II_fsf", direction(90.0, 0.0), 1.3, 1.8)
    ok &= check("SHG CTA type II noncritical along x vs Mikami: lambda (um)", nc[0] if nc else None, 1.5556, 0.001)
    nc = ncpm_wavelength(REGISTRY["CTA"], "II_fsf", direction(90.0, 90.0), 1.1, 1.5)
    ok &= check("SHG CTA type II noncritical along y vs Mikami: lambda (um)", nc[0] if nc else None, 1.2836, 0.001)
    assert ok


if __name__ == "__main__":
    for t in (test_kim2021, test_jin2020_lbo, test_jin2020_ycob_umemura, test_shg):
        try:
            t()
        except AssertionError:
            pass
    n, k = len(RESULTS), sum(RESULTS)
    m, j = len(REGRESS), sum(REGRESS)
    print(f"\nTABLE2 VALIDATION: {k}/{n} passed; documented differences unchanged: {j}/{m} ->",
          "PASS" if (k == n and j == m) else "FAIL")
    sys.exit(0 if (k == n and j == m) else 1)
