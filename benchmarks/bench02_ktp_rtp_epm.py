"""Benchmark 2: degenerate type-II symmetric GVM (EPM, g_sym = 0) in bulk KTP and RTP for
phi = 0..90 deg. Reference: Kim, Lee, Lee, Appl. Sci. 11, 565 (2021): EPM exists for all
phi = 0-90 deg, pair wavelengths 1883.8-2068.1 nm over the five KTP isomorphs.
Informative printout only. The per-crystal values of Kim 2021 (Tables 2-3; doi:10.3390/app11020565) are compared
in bench04 and, with tolerances, in check_table2.py.
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import KTP, RTP
from t1cat.gvm import degenerate_sym_gvm, INTERACTIONS
from t1cat.optics import direction, walkoffs

for mat in (KTP, RTP):
    print(f"== {mat.name}: n(1.064) = " + ", ".join(f"{v:.4f}" for v in mat.nxyz(1.064)))
    for phi in (0, 15, 30, 45, 60, 75, 90):
        rows = degenerate_sym_gvm(mat, INTERACTIONS["II_fsf"], phi, theta_grid=np.arange(0.5, 90.0, 0.5))
        txt = []
        for r in rows:
            s = direction(r["theta"], phi); lp = r["lp"]
            rho = max(walkoffs(mat, lp, 2 * lp, 2 * lp, s, "f", "s", "f")) * 180 / np.pi
            txt.append(f"theta={r['theta']:.2f} lam_pair={2e3*lp:.1f} nm rho_max={rho:.2f} deg")
        print(f"  phi={phi:2d}: " + ("; ".join(txt) if txt else "none"))
