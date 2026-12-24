"""Azimuth scan of the type-II k_p'=k_s' band at a fixed C-band photon (Table 3, Sec. 5).

For each crystal of CASES, one photon is fixed at a C-band wavelength and the band is followed in azimuth: at every
phi (steps of 0.5 deg, both ways from the atlas start point) Delta k = 0 and g_s = 0 are solved for (theta, partner
wavelength), and d_eff, walk-off and the figure of merit d_eff/rho are reported. The printout gives the phi interval
with d_eff/rho >= 90 % of its maximum and how much the partner wavelength changes over it.
Writes ``<results>/atlas/phi_scan.csv``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import direction_vectors, pm_gvm_residual, newton_2d, describe_direction
from t1cat.paths import atlas_dir

MODES = INTERACTIONS["II_fsf"]
# crystal, fixed arm, fixed wavelength (um), start point from the atlas: theta (deg), partner (um), phi (deg)
CASES = [("CTA", "li", 1.5471, 80.887, 1.6071, 21.26), ("RTP", "ls", 1.5471, 61.582, 1.3671, 4.70),
         ("KTP", "ls", 1.5550, 56.401, 1.3750, 9.32), ("RTA", "li", 1.5450, 59.875, 1.5950, 16.22),
         ("KTA", "ls", 1.5550, 52.479, 1.5850, 18.07)]
PHI_STEP_DEG = 0.5


def daughters(arm, fixed_um, partner_um):
    """(ls, li) with the photon ``arm`` ('ls' or 'li') fixed."""
    return (fixed_um, partner_um) if arm == "ls" else (partner_um, fixed_um)


def solve_at_azimuth(mat, arm, fixed_um, theta0, partner0, phi):
    """(theta, partner) with Delta k = 0 and g_s = 0 at azimuth ``phi``, from (theta0, partner0); None if no convergence."""
    def residual(x):
        ls, li = daughters(arm, fixed_um, x[1])
        s = direction_vectors(np.array(x[0]), np.array(phi)).ravel()
        return pm_gvm_residual(mat, MODES, "g_s", pump_wavelength(ls, li), ls, li, s)
    x, converged = newton_2d(residual, [theta0, partner0], steps=(1e-4, 1e-6), max_step=(1.0, 0.02),
                             tol=[1e-6, 1e-4], max_iter=40)
    return x if converged else None


def scan(name, arm, fixed_um, theta0, partner0, phi0):
    """Rows of the band of one crystal, from phi0 up to 90 deg and down to 0 deg (stops where the band ends)."""
    mat = REGISTRY[name]
    rows = []
    for sense in (+1, -1):
        theta, partner = theta0, partner0
        for phi in np.arange(phi0, 90.01 if sense > 0 else -0.01, PHI_STEP_DEG * sense):
            x = solve_at_azimuth(mat, arm, fixed_um, theta, partner, phi)
            if x is None or not (0 < x[0] < 90) or not (mat.lmin < x[1] < mat.lmax):
                break
            theta, partner = x                      # start point of the next azimuth
            ls, li = daughters(arm, fixed_um, partner)
            source = describe_direction(mat, MODES, "g_s", pump_wavelength(ls, li), ls, li, theta, phi)
            rows.append(dict(material=name, fixed=arm, **source, fom=source["deff"] / source["rho_max"]))
    return rows


if __name__ == "__main__":
    rows = [row for case in CASES for row in scan(*case)]
    d = pd.DataFrame(rows).drop_duplicates(["material", "phi"]).sort_values(["material", "phi"])
    d.to_csv(atlas_dir() / "phi_scan.csv", index=False)
    for name, g in d.groupby("material"):
        best_fom = g.fom.max(); near_best = g[g.fom >= 0.9 * best_fom]
        partner = near_best.li if g.fixed.iloc[0] == "ls" else near_best.ls
        at_best = g.loc[g.fom.idxmax()]
        print(f"{name}: phi {g.phi.min():.1f}-{g.phi.max():.1f}; max d/rho {best_fom:.3f} at phi {at_best['phi']:.1f} "
              f"(deff {at_best['deff']:.2f}, rho {at_best['rho_max']:.1f}); >=90%: phi {near_best.phi.min():.1f}-{near_best.phi.max():.1f}, "
              f"theta {near_best.theta.min():.2f}-{near_best.theta.max():.2f}, partner {partner.min()*1e3:.0f}-{partner.max()*1e3:.0f} nm, "
              f"lp {near_best.lp.min()*1e3:.1f}-{near_best.lp.max()*1e3:.1f}")
