"""Bench 08: the 2D sphere solver (t1cat.atlas.solve_pair) against the independent 1D
fixed-azimuth solvers of t1cat.gvm (degenerate_gvm_loci, nondegenerate_gvm) at off-plane
azimuths. PASS if every 1D root is found by the 2D solver within 0.01 deg."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import REGISTRY
from t1cat.gvm import degenerate_gvm_loci, nondegenerate_gvm, INTERACTIONS
from t1cat.atlas import solve_pair

CASES = [("BiBO", "II_fsf"), ("KTP", "II_fsf"), ("KTP", "II_ffs"), ("LBO", "I_fss"), ("LBO", "II_fsf"),
         ("YCOB", "II_fsf"), ("KTA (Feve 2000)", "II_ffs")]
ok, n = True, 0
for mname, inter in CASES:
    mat, modes = REGISTRY[mname], INTERACTIONS[inter]
    for phi in (30.0, 60.0):
        refs = []
        for which in ("g_s", "g_i", "g_sym"):
            try:
                degs = degenerate_gvm_loci(mat, modes, phi, which, theta_grid=np.arange(1.0, 89.6, 1.0))
            except ValueError:
                degs = []
            for r in degs:  # (
                refs.append((which, r["theta"], r["lp"], 2 * r["lp"], 2 * r["lp"]))
            lp_grid = np.arange(max(mat.lmin, 0.45) + 0.005, 0.98 / (1 / 1.3 + 1 / mat.lmax), 0.01)
            for r in nondegenerate_gvm(mat, modes, phi, 1.3, "s", which, lp_grid, theta_grid=np.arange(0.5, 90, 1.0)):
                if mat.lmin < r["li"] < mat.lmax:
                    refs.append((which, r["theta"], r["lp"], r["ls"], r["li"]))
        for which, th, lp, ls, li in refs:
            sols = [s for s in solve_pair(mat, ls, li, modes, conds=(which,), with_deff=False)]
            best = min(sols, key=lambda s: abs(s["theta"] - th) + abs(s["phi"] - phi), default=None)
            err = np.inf if best is None else abs(best["theta"] - th) + abs(best["phi"] - phi)
            flag = "ok" if err < 0.01 else "MISS"
            ok &= flag == "ok"; n += 1
            print(f"{mname:16s} {inter} phi={phi:4.0f} {which:5s} ls={ls:.4f} li={li:.4f} theta_1D={th:7.3f} "
                  f"2D=({best['theta'] if best else np.nan:7.3f},{best['phi'] if best else np.nan:7.3f}) {flag}")
print(f"BENCH08 {n} roots:", "PASS" if ok else "FAIL")

sys.exit(0 if ok else 1)
