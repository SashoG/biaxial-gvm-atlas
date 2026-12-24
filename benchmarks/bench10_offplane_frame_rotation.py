"""Bench 10: wavelength-dependent rotation of the dielectric frame for the off-plane C-band points of the
MONOCLINIC crystals (BiBO: 2-fold || x; YCOB: 2-fold || y). For mm2 crystals (KTP, RTP, CTA, ...)
the axes are fixed by symmetry and the effect does not exist.

Same model as bench07 (rotation about the 2-fold axis by alpha(lam) - alpha(lam0), D vectors rotated back
to the reference frame), now with a selectable axis, applied to:
  (a) the fixed cut (theta, phi) of the main-set point: new GVM pair (ls, li), pump, d_eff, purity;
  (b) the fixed wavelengths: required change of (theta, phi).
Spans: 1.5 deg over 0.4-1.5 um (Traum et al., Opt. Mater. Express 4, 57 (2014), measured for BiBO) and 3 deg
(pessimistic); models inv2/lin;
lam0 = 0.6328 um. For YCOB no measured span is used: the same spans are applied as a scenario.
Monkeypatching is done in this script only; t1cat itself is not modified.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas"))   # code/atlas/: purity_bands
from t1cat.paths import single_thread_blas, results_dir
single_thread_blas()                                              # before numpy is imported
import numpy as np
import pandas as pd

import t1cat.optics as O
import t1cat.atlas as AT

_n0, _e0 = O.n_modes, O.eigenmodes
ROT = dict(on=False, model="inv2", span=1.5, lam0=0.6328, axis=0)
AXIS = {"BiBO": 0, "YCOB": 1}


def alpha_rad(lam):
    lam = np.asarray(lam, dtype=float)
    f = (lambda l: -1.0 / l ** 2) if ROT["model"] == "inv2" else (lambda l: l)
    A = ROT["span"] / (f(1.5) - f(0.4))
    return np.radians(A * (f(lam) - f(ROT["lam0"])))


def Rmat(a, axis):
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def to_lam(s, a, axis):
    """ref -> lam frame; a may be an array (vector of wavelengths), broadcast against s[k]."""
    s = np.asarray(s, float)
    a = np.asarray(a, float)
    if a.ndim and s.ndim == 1:
        s = s.reshape((3,) + (1,) * a.ndim)
    c, sn = np.cos(a), np.sin(a)
    x, y, z = s
    if axis == 0:
        return np.array(np.broadcast_arrays(x + 0 * a, c * y + sn * z, -sn * y + c * z))
    return np.array(np.broadcast_arrays(c * x - sn * z, y + 0 * a, sn * x + c * z))


def n_modes_rot(mat, lam, s):
    if not ROT["on"]:
        return _n0(mat, lam, s)
    return _n0(mat, lam, to_lam(s, alpha_rad(lam), ROT["axis"]))


def eig_rot(mat, lam, s):
    if not ROT["on"]:
        return _e0(mat, lam, s)
    a = float(alpha_rad(lam))
    out = _e0(mat, lam, to_lam(s, a, ROT["axis"]))
    R = Rmat(a, ROT["axis"])     # lam frame -> ref
    for m in out.values():
        for key in ("D", "E", "S"):
            m[key] = R @ m[key]
    return out


# every index, k, k', D/E vector, walk-off and d_eff of t1cat goes through these two functions of t1cat.optics
O.n_modes, O.eigenmodes = n_modes_rot, eig_rot

from t1cat.atlas import solve_fixed_cut, describe_direction as describe
from purity_bands import purity_at_point as job
from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS

# self-check: with zero rotation the patched functions equal the originals
ROT.update(on=True, span=0.0)
s0 = AT.direction_vectors(np.array(60.0), np.array(30.0)).ravel()
assert np.allclose(O.n_modes(REGISTRY["YCOB"], 1.0, s0), _n0(REGISTRY["YCOB"], 1.0, s0))
ROT.update(on=False, span=1.5)
for ax in (0, 1):
    v = np.array([0.3, 0.5, 0.81]); a = 0.1
    assert np.allclose(to_lam(v, a, ax), Rmat(a, ax).T @ v)
    assert np.allclose(to_lam(v, np.array([a, a]), ax)[:, 1], Rmat(a, ax).T @ v)


def run(r, model, span):
    mat, modes = REGISTRY[r.material], INTERACTIONS[r.inter]
    ROT.update(on=True, model=model, span=span, axis=AXIS[r.material])
    out = dict(material=r.material, inter=r.inter, cond=r.cond, model=model, span=span, ls0=r.ls, li0=r.li, lp0=r.lp,
               th0=r.theta, ph0=r.phi, deff0=r.deff, P_T90_0=r.P_T90, P_inf0=r.P_inf,
               dalpha_p_deg=np.degrees(float(alpha_rad(r.lp))), dalpha_s_deg=np.degrees(float(alpha_rad(r.ls))),
               dalpha_i_deg=np.degrees(float(alpha_rad(r.li))))
    x = solve_fixed_cut(mat, modes, r.cond, r.theta, r.phi, r.ls, r.li)
    if x is not None:
        ls, li = x; lp = 1 / (1 / ls + 1 / li)
        row = pd.Series(describe(mat, modes, r.cond, lp, ls, li, r.theta, r.phi))
        p = job((r.material, r.inter, row))
        out.update(a_dls_nm=(ls - r.ls) * 1e3, a_dli_nm=(li - r.li) * 1e3, a_dlp_nm=(lp - r.lp) * 1e3,
                   a_deff=row.deff, a_ddeff_pct=100 * (row.deff / r.deff - 1), a_P_inf=p["P_inf"], a_P_T90=p["P_T90"])
    y = AT.refine_direction(mat, r.lp, r.ls, r.li, modes, r.cond, r.theta, r.phi, step=1.0, it=30)
    if y is not None:
        row = pd.Series(describe(mat, modes, r.cond, r.lp, r.ls, r.li, y[0], y[1]))
        out.update(b_dth=y[0] - r.theta, b_dph=y[1] - r.phi, b_deff=row.deff)
    ROT.update(on=False)
    return out


if __name__ == "__main__":
    d = pd.read_csv(results_dir() / "atlas" / "purity_cband.csv")
    d = d[(d.kind != "triple") & d.material.isin(list(AXIS))]
    rows = [run(r, m, sp) for _, r in d.iterrows() for m, sp in (("inv2", 1.5), ("lin", 1.5), ("inv2", 3.0), ("lin", 3.0))]
    o = pd.DataFrame(rows)
    o.to_csv(results_dir() / "bench10_offplane_frame_rotation.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    cols = ["material", "cond", "model", "span", "ls0", "li0", "dalpha_s_deg", "a_dls_nm", "a_dli_nm", "a_dlp_nm",
            "a_ddeff_pct", "a_P_inf", "a_P_T90", "P_T90_0", "b_dth", "b_dph"]
    print(o[[c for c in cols if c in o]].round(3).to_string(index=False))
