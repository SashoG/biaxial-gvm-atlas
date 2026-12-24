"""bench03: SHG phase-matching angles and d_eff of the new materials vs literature (principal planes).
Checks both the Sellmeier transcriptions and the d-tensor frame conversions."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.optimize import brentq
from t1cat.paths import results_dir
from t1cat.materials import REGISTRY
from t1cat.optics import direction, deff
from t1cat.gvm import delta_k, INTERACTIONS

def pm_angle(mat, lf, modes, plane, lo, hi):
    """Angle (phi for plane 'xy' at theta=90; theta for 'xz' phi=0 / 'yz' phi=90) where SHG Dk=0."""
    def s_of(a):
        if plane == "xy": return direction(90.0, a)
        if plane == "xz": return direction(a, 0.0)
        return direction(a, 90.0)
    f = lambda a: delta_k(mat, lf / 2, lf, s_of(a), modes)
    grid = np.linspace(lo, hi, 400); v = [f(a) for a in grid]
    for j in range(len(grid) - 1):
        if np.sign(v[j]) != np.sign(v[j + 1]):
            a = brentq(f, grid[j], grid[j + 1], xtol=1e-10)
            m = modes
            return a, abs(deff(mat, lf / 2, lf, lf, s_of(a), *m))
    return None, None

CASES = [  # material, lambda_F, interaction, plane, literature (angle, d_eff), source
    ("LBO", 1.0642, "I_fss", "xy", "phi=11.6 (Kato 1994 / Lin et al.), d_eff~0.83", None),
    ("LBO", 1.0642, "II_fsf", "yz", "theta=20-22 (type II yz), see Jin/SNLO", None),
    ("KTP", 1.0642, "II_fsf", "xy", "phi~23-25 (flux KTP), d_eff~3.3", None),
    ("KTA", 1.0642, "II_fsf", "xy", "phi=57.8 obs., 57.6 calc. (Kato 1994 Table I)", None),
    ("KTA (Kato 1994)", 1.0642, "II_fsf", "xy", "phi=57.8 obs., 57.6 calc. (Kato 1994 Table I)", None),
    ("KTA", 1.3188, "II_fsf", "xz", "theta=64.2 (Kato 1994 Table I, 1.3188y+1.3188z -> y)", None),
    ("KTA (Kato 1994)", 1.3188, "II_fsf", "xz", "theta=64.2 (Kato 1994 Table I)", None),
    ("CTA", 1.32, "II_fsf", "xy", "phi=64.5 obs. (Cheng 1993, 1.32 um)", None),
    ("RTP", 1.0642, "II_fsf", "xz", "theta~? (RTP type II xz) — informative", None),
]
out = []
for name, lf, inter, plane, lit, _ in CASES:
    mat = REGISTRY[name]
    lo, hi = (0.0, 90.0)
    a, d = pm_angle(mat, lf, INTERACTIONS[inter], plane, lo + 1e-3, hi - 1e-3)
    line = f"{name:16s} {lf:.4f} {inter:7s} {plane}  angle={'none' if a is None else f'{a:7.3f}'}  " \
           f"|deff|={'-' if d is None else f'{d:.3f}'} pm/V   lit: {lit}"
    print(line); out.append(line)
results_dir().mkdir(parents=True, exist_ok=True)
(results_dir() / "bench03_shg_sanity.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
