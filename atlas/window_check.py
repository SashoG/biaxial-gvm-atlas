"""Sec. S5: test of the window law P(W) = P_inf + C/W, used to extrapolate the unfiltered purity
from two windows (6 and 12 sigma). For the CTA source of Fig. 5 the purity is computed in square windows of
half-width W sigma, W = 4 ... 24, and compared with the two-point law. Writes ``<results>/atlas/window_check.csv``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import direction_vectors
from t1cat.jsa import purity_point
from t1cat.paths import atlas_dir

WINDOWS = (4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
PUMP_FWHM_NM = (10.1, 10.6)
# CTA source of Fig. 5: theta, phi (deg), ls, li (um), |D_pi| (fs/mm); crystal length 10 mm
THETA, PHI, LS, LI, D_PI = 80.887, 21.2597, 1.6071, 1.5471, 186.38
LENGTH_MM = 10.0

if __name__ == "__main__":
    mat, modes = REGISTRY["CTA"], INTERACTIONS["II_fsf"]
    lp = pump_wavelength(LS, LI)
    s = direction_vectors(np.array(THETA), np.array(PHI)).ravel()
    pixel = 2 * np.pi / (10e-3 * D_PI * 1e-12) / 12          # 12 pixels across the narrow arm, no 1 rad/ps cap
    rows = []
    for fwhm in PUMP_FWHM_NM:
        all_windows = purity_point(mat, s, modes, lp, LS, LI, LENGTH_MM, fwhm, W_list=WINDOWS, pixel=pixel, T_list=(0.9,))
        two_windows = purity_point(mat, s, modes, lp, LS, LI, LENGTH_MM, fwhm, W_list=(6.0, 12.0), pixel=pixel)
        c_per_sigma = (all_windows["P_6sig"] - two_windows["P_inf"]) * 6.0
        for W in WINDOWS:
            rows.append(dict(fwhm_nm=fwhm, W=W, P=all_windows[f"P_{W:g}sig"], law_6_12=two_windows["P_inf"] + c_per_sigma / W,
                             P_inf_6_12=two_windows["P_inf"], P_inf_all=all_windows["P_inf"]))
    d = pd.DataFrame(rows)
    d.to_csv(atlas_dir() / "window_check.csv", index=False)
    print(d.round(5).to_string(index=False))
