"""CTA type-II k_p'=k_s' band at the fixed C-band idler 1.5471 um (Sec. 5): its two principal-plane edges
(xy: theta = 90 deg; yz: phi = 90 deg) and the off-plane source of Fig. 5, with purity as in purity_bands.
Writes ``<results>/atlas/cta_edges.csv``. (table5_cband.py recomputes these points for Table 3.)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
from t1cat.paths import single_thread_blas, atlas_dir
single_thread_blas()                                              # before numpy is imported
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import direction_vectors, pm_gvm_residual, newton_2d, describe_direction
from purity_bands import purity_at_point

MAT, MODES, IDLER_UM = REGISTRY["CTA"], INTERACTIONS["II_fsf"], 1.5471
FIG5_SOURCE = (80.8870, 21.2597, 1.6071)          # theta, phi (deg), signal (um)


def solve_edge(free_angle, fixed_angle, x0):
    """(free angle, signal) with Delta k = 0 and g_s = 0 at the fixed idler, the other angle fixed at ``fixed_angle``.

    free_angle 'phi': theta = fixed_angle (xy plane for 90); 'theta': phi = fixed_angle (yz plane for 90).
    Returns the last Newton iterate (50 iterations at most).
    """
    def residual(x):
        theta, phi = (fixed_angle, x[0]) if free_angle == "phi" else (x[0], fixed_angle)
        ls = x[1]
        s = direction_vectors(np.array(theta), np.array(phi)).ravel()
        return pm_gvm_residual(MAT, MODES, "g_s", pump_wavelength(ls, IDLER_UM), ls, IDLER_UM, s)
    x, _ = newton_2d(residual, x0, steps=(1e-4, 1e-6), max_step=(1, 0.02), tol=[1e-7, 1e-5], max_iter=50)
    return x


if __name__ == "__main__":
    points = []
    phi, ls = solve_edge("phi", 90.0, [8.0, 1.614]);     points.append(("xy edge", 90.0, phi, ls))
    theta, ls = solve_edge("theta", 90.0, [59.3, 1.5498]); points.append(("yz edge", theta, 90.0, ls))
    points.append(("off-plane (Fig. 5)", *FIG5_SOURCE))
    rows = []
    for label, theta, phi, ls in points:
        source = describe_direction(MAT, MODES, "g_s", pump_wavelength(ls, IDLER_UM), ls, IDLER_UM, theta, phi)
        purity = purity_at_point(("CTA", "II_fsf", pd.Series({**source, "cond": "g_s"})))
        rows.append(dict(point=label, **{k: source[k] for k in ("lp", "ls", "li", "theta", "phi", "deff", "rho_max", "D_pi")},
                         fwhm_nm=purity.get("fwhm_nm"), P_6sig=purity.get("P_6sig"), P_inf=purity.get("P_inf"),
                         P_T90=purity.get("P_T90")))
    d = pd.DataFrame(rows)
    d.to_csv(atlas_dir() / "cta_edges.csv", index=False)
    print(d.round(4).to_string(index=False))
