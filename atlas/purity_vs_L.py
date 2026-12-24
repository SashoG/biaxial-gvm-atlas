"""Table S3: optimum unfiltered purity against crystal length at two fixed C/L-band GVM sources.

For each length L the pump bandwidth is first scanned on a grid (FWHM0(L) = 57/(L |D|), times the factors 0.3-2.0;
best P_6sig), then P_inf (6/12-sigma extrapolation) is maximised continuously (bounded Brent, +-30 % around the grid
optimum). P_inf and P_T90 at the optimum are reported.

Scaling: the optimum FWHM goes as about L^-0.6 and 1 - P_inf as about L^-0.4. The pump bandwidth balances the sinc
side lobes of the narrow arm (~1/(sigma L |D|)) against the residual quadratic phase (k_p'' - k_s'') Omega^2 L/2 of
the broad arm, which gives sigma_opt ~ L^-3/5 and 1 - P ~ L^-2/5.
Writes ``<results>/atlas/purity_vs_L.csv``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import direction_vectors
from t1cat.jsa import purity_point, nm_from_fw, narrow_arm_pixel

# crystal, lp, ls, li (um), theta, phi (deg), |D_pi| (fs/mm); lp is recomputed from (ls, li)
SOURCES = [("CTA", 0.788258, 1.6071, 1.5471, 80.8870, 21.2597, 186.3814),
           ("RTP", 0.725813, 1.5471, 1.3671, 61.5824, 4.6955, 195.4245)]
LENGTHS_MM = [5.0, 7.5, 10.0, 15.0, 20.0, 30.0]
FACTORS = [0.3, 0.45, 0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]
KAPPA = 57.0                  # scale rule FWHM_omega * L * |D| of purity_bands (asymmetric GVM)
REFINE_SPAN = 1.3             # continuous search within [best/1.3, best*1.3]


def optimum_for_length(args):
    """Optimum pump FWHM and the purities at it, for one source and one crystal length."""
    name, _, ls, li, theta, phi, D, L = args
    mat, modes = REGISTRY[name], INTERACTIONS["II_fsf"]
    lp = pump_wavelength(ls, li)
    s = direction_vectors(np.array(theta), np.array(phi)).ravel()
    fwhm0_nm = nm_from_fw(KAPPA / (L * 1e-3 * D * 1e-15 / 1e-3), lp)
    pixel = narrow_arm_pixel(L, D)
    best_fwhm, best = None, None
    for factor in FACTORS:
        o = purity_point(mat, s, modes, lp, ls, li, L, fwhm0_nm * factor, W_list=(6.0,), pixel=pixel, T_list=(0.9,))
        if best is None or o["P_6sig"] > best["P_6sig"]:
            best_fwhm, best = fwhm0_nm * factor, o

    def negative_p_inf(fwhm_nm):
        return -purity_point(mat, s, modes, lp, ls, li, L, fwhm_nm, W_list=(6.0, 12.0), pixel=pixel, T_list=())["P_inf"]
    result = minimize_scalar(negative_p_inf, bounds=(best_fwhm / REFINE_SPAN, best_fwhm * REFINE_SPAN), method="bounded",
                             options=dict(xatol=0.01))
    fwhm_opt = float(result.x)
    o = purity_point(mat, s, modes, lp, ls, li, L, fwhm_opt, W_list=(6.0, 12.0), pixel=pixel, T_list=(0.9,))
    return dict(material=name, ls=ls, li=li, L_mm=L, fwhm_nm=fwhm_opt, P_6sig=o["P_6sig"], P_12sig=o.get("P_12sig"),
                P_inf=o.get("P_inf"), P_T90=o.get("P_T90"))


if __name__ == "__main__":
    jobs = [(*source, L) for source in SOURCES for L in LENGTHS_MM]
    with Pool(worker_count()) as pool:
        rows = pool.map(optimum_for_length, jobs)
    d = pd.DataFrame(rows)
    d.to_csv(atlas_dir() / "purity_vs_L.csv", index=False)
    print(d.round(4).to_string(index=False))
