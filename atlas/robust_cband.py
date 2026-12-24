"""Robustness of the best off-plane C-band sources (purity_cband.csv) to the Sellmeier set (Table S4, BiBO and YCOB rows).

For every source of the main set that is not quasi-triple, and every alternative set of the same crystal:
  (a) fixed cut (theta, phi): solve Delta k = 0 and the same GVM condition for (ls, li), i.e. where the source moves
      if the real crystal follows the alternative set and the pump is retuned (Ti:sapphire); then d_eff, walk-off
      and purity, as in purity_bands;
  (b) fixed wavelengths (ls, li): solve for (theta, phi), i.e. the change of the cut that the alternative set needs.
A wavelength outside the measured range of the alternative set is flagged (a_in_range / b_in_range = False).

With T1_EXTRAP=1 only the Cheng 1994 sets are used, with their range extended to 3.5 um (see extend_cheng), and the
result goes to robust_cband_cheng_extrap.csv instead of robust_cband.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
import os
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from dataclasses import replace
from multiprocessing import Pool

import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import refine_direction, solve_fixed_cut, describe_direction
from purity_bands import purity_at_point
from settings import ROBUSTNESS_ALTS

CHENG_EXTRAPOLATED_LMAX = 3.5      # um


def in_range(mat, *wavelengths):
    """True if every wavelength (um) lies inside the Sellmeier range of ``mat``."""
    return all(mat.lmin <= lam <= mat.lmax for lam in wavelengths)


def robustness_row(args):
    """Cases (a) and (b) for one source ``r`` (row of purity_cband.csv) and one alternative set ``alt``."""
    r, alt = args
    mat, modes = REGISTRY[alt], INTERACTIONS[r.inter]
    out = dict(material=r.material, inter=r.inter, cond=r.cond, alt=alt, ls0=r.ls, li0=r.li, lp0=r.lp,
               th0=r.theta, ph0=r.phi, deff0=r.deff, rho0=r.rho_max, P_inf0=r.P_inf, P_T90_0=r.P_T90)
    # (a) fixed cut, retuned wavelengths
    pair = solve_fixed_cut(mat, modes, r.cond, r.theta, r.phi, r.ls, r.li)
    if pair is not None:
        ls, li = pair
        lp = pump_wavelength(ls, li)
        source = pd.Series(describe_direction(mat, modes, r.cond, lp, ls, li, r.theta, r.phi))
        purity = purity_at_point((alt, r.inter, source))
        out.update(a_ls=ls, a_li=li, a_lp=lp, a_dls_nm=(ls - r.ls) * 1e3, a_dli_nm=(li - r.li) * 1e3,
                   a_dlp_nm=(lp - r.lp) * 1e3, a_deff=source.deff, a_rho=source.rho_max, a_D_other=purity["D_other"],
                   a_P_inf=purity["P_inf"], a_P_T90=purity["P_T90"], a_P6=purity["P_6sig"],
                   a_in_range=in_range(mat, lp, ls, li))
    # (b) fixed wavelengths, new cut
    direction = refine_direction(mat, r.lp, r.ls, r.li, modes, r.cond, r.theta, r.phi, step=2.0, it=30)
    if direction is not None:
        theta, phi = direction
        source = pd.Series(describe_direction(mat, modes, r.cond, r.lp, r.ls, r.li, theta, phi))
        purity = purity_at_point((alt, r.inter, source))
        out.update(b_th=theta, b_ph=phi, b_dth=theta - r.theta, b_dph=phi - r.phi, b_deff=source.deff,
                   b_rho=source.rho_max, b_P_inf=purity["P_inf"], b_P_T90=purity["P_T90"],
                   b_in_range=in_range(mat, r.lp, r.ls, r.li))
    return out


def extend_cheng(lmax=CHENG_EXTRAPOLATED_LMAX):
    """Extend the range of the Cheng 1994 sets in REGISTRY to ``lmax`` (they are measured only to 1.5 um).

    The formula is analytic, so the JSA window may be evaluated beyond the data; every result that uses this is
    reported as extrapolated. Modifies the registry of the running process only.
    """
    for key in [k for k in REGISTRY if "Cheng 1994" in k]:
        m = REGISTRY[key]
        REGISTRY[key] = replace(m, sx=replace(m.sx, lmax=lmax), sy=replace(m.sy, lmax=lmax), sz=replace(m.sz, lmax=lmax))


# At import, not only in __main__: worker processes started with the spawn method (Windows, macOS) re-import this
# module and must see the same extended registry.
EXTRAPOLATE = os.environ.get("T1_EXTRAP") == "1"
if EXTRAPOLATE:
    extend_cheng()


if __name__ == "__main__":
    extrapolate = EXTRAPOLATE
    sources = pd.read_csv(atlas_dir() / "purity_cband.csv")
    sources = sources[sources.kind != "triple"]
    jobs = [(r, alt) for _, r in sources.iterrows() for alt in ROBUSTNESS_ALTS.get(r.material, [])
            if (not extrapolate or "Cheng" in alt)]
    print(len(jobs), "jobs", flush=True)
    with Pool(worker_count()) as pool:
        rows = pool.map(robustness_row, jobs)
    o = pd.DataFrame(rows)
    o.to_csv(atlas_dir() / f"robust_cband{'_cheng_extrap' if extrapolate else ''}.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    columns = ["material", "inter", "cond", "alt", "ls0", "li0", "a_dls_nm", "a_dli_nm", "a_dlp_nm", "a_deff", "a_P_inf",
               "a_P_T90", "a_in_range", "b_dth", "b_dph", "b_deff", "b_P_inf", "b_in_range"]
    print(o[[c for c in columns if c in o]].round(3).to_string(index=False))
