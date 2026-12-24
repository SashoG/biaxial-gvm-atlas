"""Heralded purity along the off-plane GVM bands (Fig. 4).

Each band (data set, interaction, GVM condition; points more than 2 deg from the planes) is split into NBIN equal bins
in lambda_s, and the solution with the largest |d_eff| of each bin is evaluated.

Pump bandwidth: a scale rule fitted on the OE 622047 points, FWHM_omega * L * |D_other| = KAPPA, with D_other the
GVM of the broad arm (asymmetric GVM: KAPPA = 57; EPM: KAPPA = 4.4 with D = |D_ps|), then refined over the factors
FACTORS (default 0.7/1/1.4; environment variable T1_FACTORS) by the purity in the 6-sigma window. Crystal length
L = 10 mm (asymmetric) and 2 mm (EPM), as in OE. P_inf from the 6 and 12 sigma windows; P_T90 filtered.
Points with |D_other| < 20 fs/mm (quasi-triple GVM, no narrow arm) use the OE triple-point setting (10 mm, 32 nm).

Usage: python purity_bands.py [data sets ...]    (default: the main sets; with names, writes purity_bands_<names>.csv)
Writes ``<results>/atlas/purity_bands.csv``. ``purity_at_point`` is also used by the other purity scripts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/: settings, analyze_atlas
import os
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from multiprocessing import Pool

import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import direction_vectors
from t1cat.jsa import purity_point, nm_from_fw, narrow_arm_pixel
from analyze_atlas import load_atlas
from settings import MAIN, CONDITIONS, INTERACTIONS_SHOWN

NBIN = 10
MIN_DPLANE_DEG = 2.0
# read at import: purity_refine.py sets T1_FACTORS before importing this module
FACTORS = tuple(float(x) for x in os.environ.get("T1_FACTORS", "0.7,1.0,1.4").split(","))
KAPPA = {"asym": 57.0, "epm": 4.4}          # FWHM_omega (rad/s) * L (m) * |D_other| (s/m)
LENGTH_MM = {"asym": 10.0, "epm": 2.0, "triple": 10.0}
QUASI_TRIPLE_FS_MM = 20.0                    # |D_other| below this: quasi-triple GVM
TRIPLE_FWHM_NM = 32.0


def band_samples(name, interaction, cond):
    """Atlas rows to evaluate: the max-|d_eff| off-plane solution in each of NBIN lambda_s bins of the band."""
    d = load_atlas(name, interaction)
    band = d[(d.cond == cond) & (d.dplane > MIN_DPLANE_DEG)]
    if len(band) == 0:
        return []
    band = band.assign(bin=pd.cut(band.ls, NBIN, labels=False))
    return [r for _, r in band.sort_values("deff", ascending=False).groupby("bin").head(1).iterrows()]


def purity_at_point(args):
    """Purity of one source. ``args = (data set, interaction, row)``; the row needs cond, lp, ls, li, theta, phi,
    deff, rho_max, D_ps and D_pi (fs/mm), as in the atlas files.

    Returns the source columns plus fwhm_nm (optimised pump FWHM), P_6sig, P_12sig, P_T90, P_inf, clipped6/12,
    kind ('asym', 'epm' or 'triple') and note.
    """
    name, interaction, r = args
    mat, modes = REGISTRY[name], INTERACTIONS[interaction]
    cond = r.cond
    if cond == "g_sym":
        kind, D_other = "epm", abs(r.D_ps)
    else:
        # g_s = 0: the signal travels with the pump, the idler is broad: its GVM D_pi sets the bandwidth (and vice versa)
        kind, D_other = "asym", abs(r.D_pi if cond == "g_s" else r.D_ps)
    L = LENGTH_MM[kind]
    base = dict(material=name, inter=interaction, cond=cond, lp=r.lp, ls=r.ls, li=r.li, theta=r.theta, phi=r.phi,
                deff=r.deff, rho_max=r.rho_max, D_other=D_other, L_mm=L)
    s = direction_vectors(np.array(r.theta), np.array(r.phi)).ravel()
    if D_other < QUASI_TRIPLE_FS_MM:   # no narrow arm; use the OE triple-point setting (point E: L = 10 mm, 32 nm)
        kind, L = "triple", LENGTH_MM["triple"]
        base.update(L_mm=L, note="quasi-triple GVM (|D_other|<20 fs/mm)")
        fwhm0_nm, pixel = TRIPLE_FWHM_NM, 1.0e12
    else:
        fwhm0_omega = KAPPA[kind] / (L * 1e-3 * D_other * 1e-15 / 1e-3)      # rad/s
        fwhm0_nm = nm_from_fw(fwhm0_omega, r.lp)
        pixel = narrow_arm_pixel(L, D_other)
    best = None
    for factor in FACTORS:
        o = purity_point(mat, s, modes, r.lp, r.ls, r.li, L, fwhm0_nm * factor, W_list=(6.0,), pixel=pixel, T_list=(0.9,))
        if best is None or o["P_6sig"] > best["P_6sig"]:
            best = o
    o = purity_point(mat, s, modes, r.lp, r.ls, r.li, L, best["fwhm_nm"], W_list=(6.0, 12.0), pixel=pixel, T_list=(0.9,))
    return {**base, **{k: o[k] for k in ("fwhm_nm", "P_6sig", "P_12sig", "P_T90") if k in o},
            "P_inf": o.get("P_inf", np.nan), "clipped6": o.get("clipped_6sig", 0), "clipped12": o.get("clipped_12sig", 0),
            "kind": kind, "note": base.get("note", "")}


if __name__ == "__main__":
    names = sys.argv[1:] or MAIN
    jobs = [(name, interaction, r) for name in names for interaction in INTERACTIONS_SHOWN for cond in CONDITIONS
            for r in band_samples(name, interaction, cond)]
    print(len(jobs), "points", flush=True)
    rows = []
    with Pool(worker_count()) as pool:
        for k, row in enumerate(pool.imap(purity_at_point, jobs)):   # imap: rows in a reproducible order
            rows.append(row)
            if k % 20 == 0:
                print(k, row["material"], row["inter"], row["cond"], {x: round(row.get(x, np.nan), 3) for x in ("P_inf", "P_T90")},
                      flush=True)
    out = atlas_dir() / f"purity_bands{'_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else ''}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    if not sys.argv[1:]:                      # purity_refine starts from this table, not from an older first pass
        (atlas_dir() / "purity_bands_pass1.csv").unlink(missing_ok=True)
    print("written", out)
