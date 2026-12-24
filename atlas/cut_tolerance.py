"""Cut tolerance of the off-plane C-band sources (Fig. S1).

With the cut fixed and the pump retuned, the GVM pair (ls, li) is a function of the direction (theta, phi).
Its Jacobian J = d(ls, li)/d(theta, phi) (nm/deg) is computed by central differences (0.1 deg). The singular values
of J give the most and the least sensitive cut directions: a small singular value means that a fixed wavelength
pair needs a large re-cut when the Sellmeier set changes (ill-conditioned inverse), but also that a cut error along
that direction barely moves the wavelengths. Type-II k_p'=k_s' sources of purity_cband.csv only.
Writes ``<results>/atlas/cut_tolerance.csv``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
from t1cat.paths import single_thread_blas, atlas_dir
single_thread_blas()                                              # before numpy is imported
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import solve_fixed_cut

STEP_DEG = 0.1


def pump_nm(pair):
    """Pump wavelength (nm) of a pair (ls, li) in um."""
    return 1e3 / (1 / pair[0] + 1 / pair[1])


if __name__ == "__main__":
    sources = pd.read_csv(atlas_dir() / "purity_cband.csv")
    sources = sources[(sources.kind == "asym") & (sources.cond == "g_s") & (sources.inter == "II_fsf")]
    rows = []
    h = STEP_DEG
    for _, r in sources.iterrows():
        mat, modes = REGISTRY[r.material], INTERACTIONS[r.inter]
        pair_at = lambda theta, phi: solve_fixed_cut(mat, modes, r.cond, theta, phi, r.ls, r.li)
        theta_plus, theta_minus = pair_at(r.theta + h, r.phi), pair_at(r.theta - h, r.phi)
        phi_plus, phi_minus = pair_at(r.theta, r.phi + h), pair_at(r.theta, r.phi - h)
        if any(x is None for x in (theta_plus, theta_minus, phi_plus, phi_minus)):
            continue
        J = np.column_stack([(theta_plus - theta_minus) / (2 * h), (phi_plus - phi_minus) / (2 * h)]) * 1e3    # nm/deg
        _, singular_values, Vt = np.linalg.svd(J)
        rows.append(dict(material=r.material, inter=r.inter, ls=r.ls, li=r.li, theta=r.theta, phi=r.phi,
                         dls_dth=J[0, 0], dls_dph=J[0, 1], dli_dth=J[1, 0], dli_dph=J[1, 1],
                         dlp_dth=(pump_nm(theta_plus) - pump_nm(theta_minus)) / (2 * h),
                         dlp_dph=(pump_nm(phi_plus) - pump_nm(phi_minus)) / (2 * h),
                         s_max=singular_values[0], s_min=singular_values[1], cond=singular_values[0] / singular_values[1],
                         soft_dir_deg=np.degrees(np.arctan2(Vt[1, 1], Vt[1, 0]))))   # least sensitive cut direction
    o = pd.DataFrame(rows)
    o.to_csv(atlas_dir() / "cut_tolerance.csv", index=False)
    pd.set_option("display.width", 250)
    print(o.round(2).to_string(index=False))
