"""bench06: YCOB principal-plane degenerate type-II GVM points vs Jin et al., Quantum Eng. 2, e38 (2020), Table III
(informative printout).
Jin: YCOB-yz GVM2 1244 nm th=17.1; YCOB-xy GVM1 638 phi=55.2, GVM2 1205 phi=60.5, GVM3 842 phi=47.1.
Jin's YCOB data match Umemura et al., Jpn. J. Appl. Phys. 40, 596 (2001) (stated range 0.355-1.908 um); the GVM2 points need daughters at 2.41 and
2.49 um, i.e. an extrapolation of that set. The main YCOB set of the atlas (Segonds et al., Opt. Mater. 29, 975 (2007)) differs (yz: 30.8 vs 17.1 deg).
PASS/FAIL against Jin is done in check_table2.py (test_jin2020_ycob_umemura).
Also LBO-yz check of the generic path solver (must give theta=31.92, lp=489.7 nm as bench05).
"""
import sys, os, numpy as np
from dataclasses import replace
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t1cat.paths import results_dir
from t1cat.materials import REGISTRY
from t1cat.gvm import degenerate_gvm_loci_path, degenerate_sym_gvm_path, INTERACTIONS
from t1cat.optics import direction, deff

out = []
def P(s):
    print(s); out.append(s)

PLANES = {"yz": (lambda t: direction(t, 90.0), np.arange(0.25, 90.0, 0.25), "theta"),
          "xy": (lambda t: direction(90.0, t), np.arange(0.25, 180.0, 0.25), "phi")}
_u = REGISTRY["YCOB (Umemura 2001)"]
YCOB_U_EXT = replace(_u, name="YCOB (Umemura 2001, extended to 2.6 um)", sx=replace(_u.sx, lmax=2.6),
                     sy=replace(_u.sy, lmax=2.6), sz=replace(_u.sz, lmax=2.6))
REG = dict(REGISTRY, **{YCOB_U_EXT.name: YCOB_U_EXT})
CASES = [("LBO", "yz"), ("YCOB", "yz"), ("YCOB", "xy"), (YCOB_U_EXT.name, "yz"), (YCOB_U_EXT.name, "xy")]
for name, plane in CASES:
    mat = REG[name]; dirfun, grid, lab = PLANES[plane]
    P(f"== {name}-{plane}")
    for inter in ("II_fsf", "II_ffs"):
        modes = INTERACTIONS[inter]
        for which in ("g_s", "g_i"):
            for r in degenerate_gvm_loci_path(mat, modes, dirfun, which=which, theta_grid=grid):
                if r["lp"] is None: continue
                lp = r["lp"]; d = deff(mat, lp, 2 * lp, 2 * lp, dirfun(r["t"]), *modes)
                P(f"  {inter} {which}=0: {lab}={r['t']:6.2f} lp={1e3*lp:7.1f} nm deff={d:+.3f}")
        for r in degenerate_sym_gvm_path(mat, modes, dirfun, theta_grid=grid):
            lp = r["lp"]; d = deff(mat, lp, 2 * lp, 2 * lp, dirfun(r["t"]), *modes)
            P(f"  {inter} g_sym=0: {lab}={r['t']:6.2f} lp={1e3*lp:7.1f} nm deff={d:+.3f}")
results_dir().mkdir(parents=True, exist_ok=True)
(results_dir() / "bench06_ycob_jin2020.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
