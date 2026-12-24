"""Sources of Table 3 of the paper for the focused-beam model, and a parallel scan over the three waists.

The source parameters (direction, wavelengths, d_eff, optimal pump bandwidth, GVM of the narrow arm) are read from
``<results>/atlas/table5_points.csv`` (written by atlas/table5_cband.py).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the t1cat package
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import direction_vectors
from focus import Source, Beam, waves_of, spectral_grid, evaluate

TABLE5 = atlas_dir() / "table5_points.csv"
MODES = INTERACTIONS["II_fsf"]
_CACHE = {}


def prepared(name, edge, walkoff=True, L=10e-3, fwhm_nm=None, W=6.0):
    """Source, waves and spectral grid of the Table 3 row (crystal ``name``, ``edge``), cached per process."""
    key = (name, edge, walkoff, L, fwhm_nm, W)
    if key not in _CACHE:
        t5 = pd.read_csv(TABLE5)
        row = t5[(t5.material == name) & (t5.edge == edge)].iloc[0]
        s = direction_vectors(np.array(row.theta), np.array(row.phi)).ravel()
        src = Source(REGISTRY[name], s, MODES, row.lp, row.ls, row.li, abs(row.deff), L)
        waves = waves_of(src.mat, s, MODES, src.lp, src.ls, src.li, walkoff)
        grid = spectral_grid(src, fwhm_nm or row.fwhm_nm, W, abs(row.D_pi))
        _CACHE[key] = dict(src=src, row=row, waves=waves, grid=grid, fwhm_nm=fwhm_nm or row.fwhm_nm)
    return _CACHE[key]


def run(job):
    """One point: job = dict(name, edge, w_p, w_s, w_i in m, and optionally walkoff, L, fwhm_nm, pump_tl_at,
    nz, n_table). A waist is one number (round beam) or a pair (along e1, along e2) of ``focus.transverse_basis``."""
    job = dict(job)
    w_p, w_s, w_i = job.pop("w_p"), job.pop("w_s"), job.pop("w_i")
    tl = job.pop("pump_tl_at", "entrance")
    nz, n_table = job.pop("nz", 400), job.pop("n_table", 3001)
    d = prepared(**job)
    out = evaluate(d["src"], d["waves"], [Beam(w_p), Beam(w_s), Beam(w_i)], d["grid"], nz=nz, n_table=n_table,
                   pump_tl_at=tl)
    res = dict(name=job["name"], edge=job["edge"], walkoff=job.get("walkoff", True), L_mm=d["src"].L * 1e3,
               pump_fwhm_nm=d["fwhm_nm"])
    for key, w in (("w_p", w_p), ("w_s", w_s), ("w_i", w_i)):
        if np.isscalar(w):
            res[key + "_um"] = w * 1e6
        else:
            res[key + "1_um"], res[key + "2_um"] = w[0] * 1e6, w[1] * 1e6
    res.update({k: float(v) for k, v in out.items()})
    return res


def scan(jobs, workers=None):
    """Evaluate a list of jobs in parallel; returns a DataFrame in the order of ``jobs``."""
    with Pool(workers or worker_count()) as pool:
        return pd.DataFrame(pool.map(run, jobs, chunksize=4))
