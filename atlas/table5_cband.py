"""Table 3 of the paper: the type-II k_p'=k_s' band at a fixed C-band wavelength, at its two principal-plane edges
(solved exactly in the plane) and, for CTA, the off-plane source of Fig. 5. Purity as in purity_bands; FWHM of both
photons from the marginals of the joint spectral intensity (6-sigma window, unfiltered).

Edges: xz -> phi = 0, yz -> phi = 90 deg (theta free); xy -> theta = 90 deg (phi free). The CTA band passes the x axis
and ends on the xy plane at this idler (Sec. 4.1). Writes ``<results>/atlas/table5_points.csv``.
``solve_in_plane`` is also used by robust_edges.py and paper_figs/make_figures.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from multiprocessing import Pool

import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import direction_vectors, pm_gvm_residual, newton_2d, describe_direction
from t1cat.jsa import axes, jsa, fw_from_nm, sigma_of, C
from purity_bands import purity_at_point

MODES = INTERACTIONS["II_fsf"]
# crystal, fixed arm, fixed wavelength (um), [(edge label, plane, start angle along the plane (deg), start partner (um))]
CASES = [("CTA", "li", 1.5471, [("xy", "xy", 8.0, 1.614), ("yz", "yz", 59.3, 1.5498)]),
         ("RTA", "li", 1.5450, [("xz", "xz", 60.6, 1.598), ("yz", "yz", 51.1, 1.554)]),
         ("KTA", "ls", 1.5550, [("xz", "xz", 50.4, 1.719), ("yz", "yz", 47.4, 1.562)]),
         ("RTP", "ls", 1.5471, [("xz", "xz", 61.6, 1.368), ("yz", "yz", 54.6, 1.248)]),
         ("KTP", "ls", 1.5550, [("xz", "xz", 56.6, 1.377), ("yz", "yz", 50.5, 1.284)])]
# crystal, fixed arm, fixed wavelength, label, theta, phi, partner: the source of Fig. 5
OFFPLANE = [("CTA", "li", 1.5471, "off", 80.887, 21.2597, 1.6071)]
TABLE_ORDER = {"CTA": 0, "RTA": 1, "KTA": 2, "RTP": 3, "KTP": 4}
EDGE_ORDER = {"xy": 0, "xz": 0, "off": 1, "yz": 2}
LENGTH_M = 10e-3


def plane_angles(plane, angle):
    """(theta, phi) of the point at ``angle`` along a principal plane (theta for xz/yz, phi for xy)."""
    return {"xz": (angle, 0.0), "yz": (angle, 90.0), "xy": (90.0, angle)}[plane]


def daughters(arm, fixed_um, partner_um):
    """(ls, li) with the photon ``arm`` ('ls' or 'li') fixed."""
    return (fixed_um, partner_um) if arm == "ls" else (partner_um, fixed_um)


def solve_in_plane(mat, arm, fixed_um, plane, angle0, partner0):
    """(angle along the plane, partner wavelength) of the type-II k_p'=k_s' point with one photon fixed at
    ``fixed_um``, by Newton from (angle0, partner0). Raises RuntimeError if it does not converge in 60 steps."""
    def residual(x):
        ls, li = daughters(arm, fixed_um, x[1])
        s = direction_vectors(*map(np.array, plane_angles(plane, x[0]))).ravel()
        return pm_gvm_residual(mat, MODES, "g_s", pump_wavelength(ls, li), ls, li, s)
    x, converged = newton_2d(residual, [angle0, partner0], steps=(1e-4, 1e-6), max_step=(1, 0.02),
                             tol=[1e-7, 1e-5], max_iter=60)
    if not converged:
        raise RuntimeError(f"no convergence: {mat.name if hasattr(mat, 'name') else mat} {plane}")
    return x


def fwhm_nm(profile, omega):
    """FWHM (nm, at the peak wavelength) of a sampled spectral profile against angular frequency ``omega``.

    The half-maximum crossings are interpolated linearly; NaN if the profile does not fall below one half.
    """
    p = profile / profile.max()
    peak = int(np.argmax(p))

    def half_crossing(indices):
        for j in indices:
            if p[j] < 0.5:
                j_inside = j + (1 if indices.step < 0 else -1)
                return omega[j] + (0.5 - p[j]) * (omega[j_inside] - omega[j]) / (p[j_inside] - p[j])
        return np.nan
    low, high = half_crossing(range(peak, -1, -1)), half_crossing(range(peak, len(p)))
    lam = 2 * np.pi * C / omega[peak]
    return abs(high - low) * lam ** 2 / (2 * np.pi * C) * 1e9


def photon_bandwidths(name, source, pump_fwhm_nm, W=6.0):
    """FWHM (nm) of the signal and idler marginals of the joint spectral intensity for a 10-mm crystal."""
    mat = REGISTRY[name]
    s = direction_vectors(np.array(source["theta"]), np.array(source["phi"])).ravel()
    wp0, ws0, wi0 = (2 * np.pi * C / (lam * 1e-6) for lam in (source["lp"], source["ls"], source["li"]))
    fw = fw_from_nm(pump_fwhm_nm, source["lp"])
    narrow = 2 * np.pi / (LENGTH_M * abs(source["D_pi"]) * 1e-15 / 1e-3)       # rad/s, narrow-arm PM width
    ws, wi, _ = axes(mat, ws0, wi0, W * sigma_of(fw), min(1e12, narrow / 12))
    intensity = np.abs(jsa(mat, s, MODES, wp0, ws, wi, LENGTH_M, fw)) ** 2
    return fwhm_nm(intensity.sum(axis=1), ws), fwhm_nm(intensity.sum(axis=0), wi)


def table_row(item):
    """One row of Table 3 from (crystal, edge label, fixed arm, fixed wavelength, theta, phi, partner)."""
    name, edge, arm, fixed_um, theta, phi, partner = item
    mat = REGISTRY[name]
    ls, li = daughters(arm, fixed_um, partner)
    source = describe_direction(mat, MODES, "g_s", pump_wavelength(ls, li), ls, li, theta, phi)
    purity = purity_at_point((name, "II_fsf", pd.Series(source)))
    fwhm_signal, fwhm_idler = photon_bandwidths(name, source, purity["fwhm_nm"])
    return dict(material=name, edge=edge, fixed=arm, lC=fixed_um,
                **{k: source[k] for k in ("lp", "ls", "li", "theta", "phi", "deff", "rho_max", "D_pi")},
                fom=source["deff"] / source["rho_max"], fwhm_nm=purity["fwhm_nm"], P_6sig=purity["P_6sig"],
                P_inf=purity["P_inf"], P_T90=purity["P_T90"], fwhm_s_nm=fwhm_signal, fwhm_i_nm=fwhm_idler)


def table_items():
    """Solved edge points and the off-plane source, as inputs of table_row."""
    items = []
    for name, arm, fixed_um, edges in CASES:
        for edge, plane, angle0, partner0 in edges:
            angle, partner = solve_in_plane(REGISTRY[name], arm, fixed_um, plane, angle0, partner0)
            theta, phi = plane_angles(plane, angle)
            items.append((name, edge, arm, fixed_um, theta, phi, partner))
    for name, arm, fixed_um, edge, theta, phi, partner in OFFPLANE:
        items.append((name, edge, arm, fixed_um, theta, phi, partner))
    return items


if __name__ == "__main__":
    with Pool(worker_count()) as pool:
        rows = pool.map(table_row, table_items())
    o = pd.DataFrame(rows)
    o = (o.assign(_k=o.material.map(TABLE_ORDER), _e=o.edge.map(EDGE_ORDER))
          .sort_values(["_k", "_e"]).drop(columns=["_k", "_e"]))
    o.to_csv(atlas_dir() / "table5_points.csv", index=False)
    pd.set_option("display.width", 250)
    print(o.round(4).to_string(index=False))
