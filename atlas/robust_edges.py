"""Tables 4 and S4 of the paper: fixed-cut robustness of every source of Table 3 (both principal-plane
edges and the CTA off-plane source) against each alternative Sellmeier set of the same crystal.

The cut (theta, phi) is fixed by the main set, the crystal is assumed to follow the alternative set, and the pump is
retuned: Delta k = 0 and g_s = 0 are solved for (ls, li) at the fixed direction (t1cat.atlas.solve_fixed_cut).
Purity as in purity_bands. Cheng 1994 (prism data to 1.5 um) is evaluated beyond its range and flagged
(extrap = True). For the edge sources, also the partner that the alternative set needs at the design C-band
wavelength on the same plane (same_plane_*). Reads table5_points.csv, writes ``<results>/atlas/robust_edges.csv``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from multiprocessing import Pool

import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import solve_fixed_cut, describe_direction
from robust_cband import extend_cheng, in_range
from purity_bands import purity_at_point
from settings import ROBUSTNESS_ALTS, SBAND, CBAND, LBAND
from table5_cband import solve_in_plane

extend_cheng()          # at import, so that spawned workers (Windows, macOS) see the same registry
MODES = INTERACTIONS["II_fsf"]


def telecom_band(lam):
    """'S', 'C' or 'L' for a wavelength in um, '-' outside these bands."""
    for name, (lo, hi) in (("S", SBAND), ("C", CBAND), ("L", LBAND)):
        if lo <= lam < hi:
            return name
    return "-"


def robustness_row(args):
    """Fixed-cut result of one Table 3 source ``r`` for one alternative set ``alt``."""
    r, alt = args
    mat = REGISTRY[alt]
    out = dict(material=r.material, edge=r.edge, alt=alt, extrap="Cheng 1994" in alt, ls0=r.ls, li0=r.li, lp0=r.lp,
               theta=r.theta, phi=r.phi, P_inf0=r.P_inf, P_T90_0=r.P_T90)
    pair = solve_fixed_cut(mat, MODES, "g_s", r.theta, r.phi, r.ls, r.li)
    if pair is not None:
        ls, li = pair
        lp = pump_wavelength(ls, li)
        source = pd.Series(describe_direction(mat, MODES, "g_s", lp, ls, li, r.theta, r.phi))
        purity = purity_at_point((alt, "II_fsf", source))
        out.update(ls=ls, li=li, lp=lp, dls_nm=(ls - r.ls) * 1e3, dli_nm=(li - r.li) * 1e3, dlp_nm=(lp - r.lp) * 1e3,
                   band_s=telecom_band(ls), band_i=telecom_band(li), deff=source.deff, rho=source.rho_max,
                   P_inf=purity["P_inf"], P_T90=purity["P_T90"], in_range=in_range(mat, lp, ls, li))
    # partner that the alternative set needs at the design C-band wavelength, on the same edge plane (not for "off")
    if r.edge != "off":
        fixed_um = r.li if r.fixed == "li" else r.ls
        angle0 = r.phi if r.edge == "xy" else r.theta
        partner0 = r.ls if r.fixed == "li" else r.li
        try:
            angle, partner = solve_in_plane(mat, r.fixed, fixed_um, r.edge, angle0, partner0)
            out.update(same_plane_angle=angle, same_plane_partner=partner,
                       same_plane_dpartner_nm=(partner - partner0) * 1e3)
        except RuntimeError:
            pass
    return out


if __name__ == "__main__":
    sources = pd.read_csv(atlas_dir() / "table5_points.csv")
    jobs = [(r, alt) for _, r in sources.iterrows() for alt in ROBUSTNESS_ALTS.get(r.material, [])]
    with Pool(worker_count()) as pool:
        o = pd.DataFrame(pool.map(robustness_row, jobs))
    o.to_csv(atlas_dir() / "robust_edges.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    columns = ["material", "edge", "alt", "ls0", "li0", "ls", "li", "dls_nm", "dli_nm", "dlp_nm", "band_s", "band_i", "deff",
               "rho", "P_inf", "P_T90", "in_range", "same_plane_angle", "same_plane_partner", "same_plane_dpartner_nm"]
    print(o[[c for c in columns if c in o]].round(4).to_string(index=False))
