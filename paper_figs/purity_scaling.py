"""Data and model of Fig. 4: optimised purity against the scaled dispersion beta.

    beta = |k_p'' - k_b''| / (L D^2)        (Eq. 6 of the paper, dimensionless)

b is the photon group-velocity-matched to the pump (the broad arm) and D the mismatch of the other (narrow) arm.
Model: Delta k L = y + (beta/2) x^2, where x and y are the detunings of the broad and the narrow photon times L|D|; the
pump bandwidth is optimised for each beta and the purity is taken in the 6-sigma window, as for the atlas points. No
parameter is fitted to the points.

Used by make_figures.fig4. Reads <results>/atlas/purity_bands.csv and purity_vs_L.csv.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from t1cat.atlas import direction_vectors
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.materials import REGISTRY
from t1cat.optics import C, k_mode
from t1cat.paths import atlas_dir

# sources of purity_vs_L.py (Table S3): ls, li (um), theta, phi (deg), |D_pi| (fs/mm)
LENGTH_SOURCES = {"CTA": (1.6071, 1.5471, 80.8870, 21.2597, 186.3814),
                  "RTP": (1.5471, 1.3671, 61.5824, 4.6955, 195.4245)}


def k_second(mat, lam_um, s, mode):
    """Group-velocity dispersion k'' (fs^2/mm) along ``s``, fourth-order central differences."""
    omega = 2 * np.pi * C / (lam_um * 1e-6)
    h = 2e-3 * omega
    k = k_mode(mat, omega + h * np.arange(-2, 3), s, mode)
    return (-k[0] + 16 * k[1] - 30 * k[2] + 16 * k[3] - k[4]) / (12 * h * h) * 1e27


def scaled_dispersion(name, cond, lp, ls, li, theta, phi, L_mm, D_fs_mm):
    """beta of a type-II asymmetric-GVM source (``cond`` 'g_s' or 'g_i')."""
    mat, (mode_p, mode_s, mode_i) = REGISTRY[name], INTERACTIONS["II_fsf"]
    s = direction_vectors(np.array(theta), np.array(phi)).ravel()
    broad = k_second(mat, ls, s, mode_s) if cond == "g_s" else k_second(mat, li, s, mode_i)
    return abs(k_second(mat, lp, s, mode_p) - broad) / (L_mm * D_fs_mm ** 2)


def model_purity(beta, sigma, W=6.0, pixels=12):
    """Purity of the one-parameter model; ``sigma`` is the pump width times L|D|."""
    x = np.linspace(-W * sigma, W * sigma, int(2 * W * sigma / (2 * np.pi / pixels)) + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    half_phase = 0.5 * (Y + 0.5 * beta * X ** 2)
    f = np.exp(-(X + Y) ** 2 / (2 * sigma ** 2)) * np.sinc(half_phase / np.pi) * np.exp(1j * half_phase)
    gram = f.conj().T @ f                       # sum of lambda_k^2 without the singular values
    return float(np.sum(np.abs(gram) ** 2) / np.trace(gram).real ** 2)


def model_curve(betas):
    """Model purity at the optimal pump bandwidth for each beta."""
    purity = []
    for beta in betas:
        sigma0 = 33.0 * (beta / 6e-4) ** -0.4
        r = minimize_scalar(lambda q: -model_purity(beta, sigma0 * q), bounds=(0.4, 1.6), method="bounded",
                            options=dict(xatol=0.02))
        purity.append(-r.fun)
    return np.array(purity)


def band_points():
    """Type-II asymmetric-GVM rows of purity_bands.csv with |D| >= 20 fs/mm, with their beta."""
    t = pd.read_csv(atlas_dir() / "purity_bands.csv")
    t = t[(t.inter == "II_fsf") & (t.cond != "g_sym") & (t.kind == "asym")].copy()
    t["beta"] = [scaled_dispersion(r.material, r.cond, r.lp, r.ls, r.li, r.theta, r.phi, r.L_mm, r.D_other)
                 for r in t.itertuples()]
    return t


def length_points():
    """Rows of purity_vs_L.csv (Table S3) with their beta."""
    v = pd.read_csv(atlas_dir() / "purity_vs_L.csv")
    beta = []
    for r in v.itertuples():
        ls, li, theta, phi, D = LENGTH_SOURCES[r.material]
        beta.append(scaled_dispersion(r.material, "g_s", pump_wavelength(ls, li), ls, li, theta, phi, r.L_mm, D))
    return v.assign(beta=beta)
