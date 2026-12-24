"""bench05: LBO principal-plane GVM points vs Jin et al., Quantum Eng. 2, e38 (2020), doi:10.1002/que2.38, Tables III-IV.
Jin: LBO-xz GVM3 lp=647 nm theta=4.7 deff=-0.64; LBO-yz GVM1 lp=491 theta=31.8 deff=-0.58,
GVM2 lp=864 theta=33.9 deff=-0.52 (degenerate type II); nondegenerate LBO-xz GVM1:
515 -> 772 + 1550 nm, theta=22.0, deff=-0.47; 516 -> 850 + 1310 nm, theta=16.0, deff=-0.56.
Jin's LBO Sellmeier source is not stated (d_eff from SNLO). Ours: Kato, IEEE J. Quantum Electron. 30, 2950 (1994);
d tensor: Roberts, IEEE J. Quantum Electron. 28, 2057 (1992), Table VI.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t1cat.paths import results_dir
from t1cat.materials import LBO
from t1cat.gvm import degenerate_gvm_loci, degenerate_sym_gvm, INTERACTIONS
from t1cat.optics import direction, deff

out = []
def P(s):
    print(s); out.append(s)

grid = np.arange(0.25, 90.0, 0.25)
P("== degenerate type II, principal planes")
for inter in ("II_fsf", "II_ffs"):
    modes = INTERACTIONS[inter]
    for phi, plane in ((0, "xz"), (90, "yz")):
        for which in ("g_s", "g_i"):
            for r in degenerate_gvm_loci(LBO, modes, phi, which=which, theta_grid=grid):
                if r["lp"] is None: continue
                s = direction(r["theta"], phi); lp = r["lp"]
                d = deff(LBO, lp, 2 * lp, 2 * lp, s, *modes)
                P(f"{inter} {plane} {which}=0: theta={r['theta']:6.2f} lp={1e3*lp:7.1f} nm deff={d:+.3f}")
        for r in degenerate_sym_gvm(LBO, modes, phi, theta_grid=grid):
            s = direction(r["theta"], phi); lp = r["lp"]
            d = deff(LBO, lp, 2 * lp, 2 * lp, s, *modes)
            P(f"{inter} {plane} g_sym=0: theta={r['theta']:6.2f} lp={1e3*lp:7.1f} nm deff={d:+.3f}")

P("== nondegenerate, xz plane (phi=0): one daughter fixed at 1550 / 1310 nm, Dk=0 and GVM1 (g=0)")
from t1cat.gvm import nondegenerate_gvm
for inter in ("I_fss", "II_fsf", "II_ffs"):
    modes = INTERACTIONS[inter]
    for lfix in (1.550, 1.310):
        for role in ("s", "i"):
            for which in ("g_s", "g_i"):
                for r in nondegenerate_gvm(LBO, modes, 0, lfix, role, which, np.arange(0.40, 0.62, 0.0025)):
                    d = deff(LBO, r["lp"], r["ls"], r["li"], direction(r["theta"], 0), *modes)
                    P(f"{inter} xz fixed {role}={1e3*lfix:.0f} {which}=0: theta={r['theta']:6.2f} lp={1e3*r['lp']:6.1f} "
                      f"ls({modes[1]})={1e3*r['ls']:7.1f} li({modes[2]})={1e3*r['li']:7.1f} deff={d:+.3f}")
results_dir().mkdir(parents=True, exist_ok=True)
(results_dir() / "bench05_lbo_jin2020.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
