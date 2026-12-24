"""Bench 09: t1cat.jsa (direction-general purity) against the purities of the featured points A-E of
A. Gaydardzhiev, Opt. Express 34(26), 50621 (2026) ("OE 2026" below), Table 1.

Reference values: bibojsa v1.1.0, Zenodo, doi:10.5281/zenodo.23510815 (code and data of OE 2026; https://github.com/SashoG/bibojsa), file bibojsa/survey/window_tail.csv (columns P_6sig, P_12sig, P_T90_6sig;
written by bibojsa/examples/window_tail.py, principal planes only). Same crystal length L, pump FWHM, windows of
6 and 12 sigma and pixel 0.25 rad/ps as there. Material data: BiBO, Petrov et al., Laser Photon. Rev. 4, 53 (2010),
Table 2 (Sellmeier) and Kleinman-averaged d of the same paper, as in OE 2026.
PASS if each purity agrees within 2e-3."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t1cat.materials import BIBO
from t1cat.optics import direction
from t1cat.jsa import purity_point

# tag, s, modes(p,s,i), lp, ls, li, L, fwhm, ref P_6, P_12, P_T90 (window_tail.csv of bibojsa v1.1.0)
X = lambda th: direction(th, 0.0)
PTS = [("A", X(45.96827), ("f", "s", "f"), 0.682241, 1.364482, 1.364482, 10, 8, 0.94877, 0.94546, 0.98755),
       ("B", X(41.35980), ("f", "s", "f"), 0.722000, 1.155982, 1.923690, 10, 12, 0.94389, 0.94073, 0.98467),
       ("C", X(46.10995), ("f", "s", "f"), 1.116841, 2.233682, 2.233682, 10, 16, 0.93852, 0.93388, 0.98402),
       ("D", X(43.77035), ("f", "s", "f"), 0.869583, 1.739166, 1.739166, 2, 12, 0.83282, 0.81528, 0.91883),
       ("E", X(11.03604), ("f", "s", "s"), 0.818696, 1.637392, 1.637392, 10, 32, 0.21359, 0.21187, 0.23043)]
ok = True
for tag, s, modes, lp, ls, li, L, bw, r6, r12, r90 in PTS:
    o = purity_point(BIBO, s, modes, lp, ls, li, L, bw, W_list=(6.0, 12.0), pixel=0.25e12)
    got = (o["P_6sig"], o["P_12sig"], o["P_T90"])
    flags = ["ok" if abs(a - b) < 2e-3 else "DIFF" for a, b in zip(got, (r6, r12, r90))]
    ok &= all(f == "ok" for f in flags)
    print(f"{tag}: P6 {got[0]:.5f} ({r6}) {flags[0]} | P12 {got[1]:.5f} ({r12}) {flags[1]} | "
          f"PT90 {got[2]:.5f} ({r90}) {flags[2]} | P_inf {o.get('P_inf', np.nan):.4f}")
print("BENCH09", "PASS" if ok else "FAIL")

sys.exit(0 if ok else 1)
