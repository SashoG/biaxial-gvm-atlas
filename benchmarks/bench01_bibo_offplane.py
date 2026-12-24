"""Benchmark 1: BiBO degenerate GVM point A off the x-z plane.

Physics: point A of A. Gaydardzhiev, Opt. Express 34(26), 50621 (2026) ("OE 2026" below), Table 1: x-z plane, oeo = modes (f,s,f), k_p' = k_s' (g_s = 0), degenerate.
Its continuation off the plane, phi = 0 -> 90 deg, is stated in OE 2026, Sec. 5.3: pump 682 -> 646 nm,
|Delta_31| 169 -> 174 fs/mm.

Material data (the same in t1cat and in the reference code):
  * Sellmeier: Miyata-Umemura-Kato fit in Petrov et al., Laser Photon. Rev. 4, 53 (2010), Table 2 (0.32-3.09 um);
  * d tensor: point group 2, Kleinman-averaged coefficients of the same paper.

Reference values (REF): computed with an independent numpy/scipy code that does not share code with t1cat or
bibojsa (eigenvectors of the index-ellipsoid section, Richardson k'). Published in bibojsa v1.1.0, Zenodo, doi:10.5281/zenodo.23510815 (code and data of OE 2026; https://github.com/SashoG/bibojsa),
file manuscript/exploration_2026-09-21/offplane_degenerate_loci.csv, rows assign=fsf, target=0, first octant
(theta < 90 deg), columns theta_deg, pump_nm, abs_deff, rho_max_mrad, scale_fs_mm.

This is a check of the code against a second implementation with the same input data, not against a measurement.
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import BIBO
from t1cat.gvm import degenerate_gvm_loci, gvm, INTERACTIONS
from t1cat.optics import direction, deff, walkoffs

REF = {  # phi: (theta, pump_nm, |deff|, rho_max_mrad, |D31| fs/mm)  -- offplane_degenerate_loci.csv, first octant
    0: (45.97, 682.2, 2.224, 85.4, 169.4),
    45: (34.22, 657.5, 0.638, 67.0, 173.0),
    90: (24.23, 645.5, 0.000, 50.9, 173.9),
}
modes = INTERACTIONS["II_fsf"]
ok = True
print("phi | theta (ref) | pump nm (ref) | |deff| (ref) | rho_max mrad (ref) | |D_pi| fs/mm (ref)")
for phi, ref in REF.items():
    rows = degenerate_gvm_loci(BIBO, modes, phi, "g_s", theta_grid=np.arange(1.0, 89.6, 0.5))
    if not rows:
        print(phi, "NO ROOT"); ok = False; continue
    r = min(rows, key=lambda r: abs(r["theta"] - ref[0]))
    s = direction(r["theta"], phi); lp = r["lp"]
    g = gvm(BIBO, lp, 2 * lp, s, modes)
    de = abs(deff(BIBO, lp, 2 * lp, 2 * lp, s, *modes))
    rho = max(walkoffs(BIBO, lp, 2 * lp, 2 * lp, s, *modes)) * 1e3
    got = (r["theta"], lp * 1e3, de, rho, abs(g["D_pi_fs_mm"]))
    tol = (0.02, 0.2, 0.002, 0.2, 0.2)
    flags = ["ok" if abs(a - b) <= t else "DIFF" for a, b, t in zip(got, ref, tol)]
    ok &= all(f == "ok" for f in flags)
    print(f"{phi:3d} | " + " | ".join(f"{a:.3f} ({b}) {f}" for a, b, f in zip(got, ref, flags)))
print("BENCH01", "PASS" if ok else "FAIL")

sys.exit(0 if ok else 1)
