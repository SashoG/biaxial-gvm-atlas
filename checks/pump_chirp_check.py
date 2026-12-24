"""Sec. 4.3: where does the offset of the purity from the beta model (Fig. 4) come from?

Eq. (jsa), f = alpha(ws + wi) sinc(dk L/2) exp(i dk L/2), describes a pump that is transform-limited at the ENTRANCE
face. For a pump that is transform-limited at the crystal CENTRE the pump amplitude carries exp(-i k_p(ws + wi) L/2);
the remaining phase, -(k_s(ws) + k_i(wi)) L/2, is separable, so the purity is that of the real amplitude
alpha(ws + wi) sinc(dk L/2), with the signs of the sinc lobes kept (not of |f|).

For every type-II point of ``<results>/atlas/purity_scaling.csv`` whose 6-sigma window is not clipped, the script computes the purity of
f (entrance) and of alpha sinc (centre) in the 6-sigma window and compares both with the beta model (column P_model).

Usage:  python pump_chirp_check.py        (writes ``<results>/atlas/pump_chirp_check.csv``)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the t1cat package
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import direction_vectors
from t1cat.optics import C, k_mode
from t1cat.jsa import jsa, axes, schmidt_purity, fw_from_nm, sigma_of, narrow_arm_pixel
from t1cat.paths import atlas_dir


def main():
    d = pd.read_csv(atlas_dir() / "purity_scaling.csv")
    d = d[(d.clipped6 == 0) & d.P_model.notna() & d.cond.isin(["g_s", "g_i"]) & d.inter.str.startswith("II")]
    rows = []
    for r in d.itertuples():
        mat, modes = REGISTRY[r.material], INTERACTIONS[r.inter]
        s = direction_vectors(np.array(r.theta), np.array(r.phi)).ravel()
        wp0, ws0, wi0 = (2 * np.pi * C / (lam * 1e-6) for lam in (r.lp, r.ls, r.li))
        fw = fw_from_nm(r.fwhm_nm, r.lp)
        pixel = narrow_arm_pixel(r.L_mm, abs(r.D_other))
        ws, wi, clipped = axes(mat, ws0, wi0, 6.0 * sigma_of(fw), pixel)
        f = jsa(mat, s, modes, wp0, ws, wi, r.L_mm * 1e-3, fw)
        # the same half phase dk L/2 as in t1cat.jsa.jsa, to remove the factor exp(i dk L/2)
        Ws, Wi = np.meshgrid(ws, wi, indexing="ij")
        half_phase = (k_mode(mat, (Ws + Wi).ravel(), s, modes[0]).reshape(Ws.shape) - k_mode(mat, ws, s, modes[1])[:, None]
                      - k_mode(mat, wi, s, modes[2])[None, :]) * r.L_mm * 1e-3 / 2.0
        f_centre = (f * np.exp(-1j * half_phase)).real
        rows.append(dict(material=r.material, cond=r.cond, L_mm=r.L_mm, li=r.li, fwhm_nm=r.fwhm_nm, P_csv=r.P_6sig,
                         P_entrance=schmidt_purity(f), P_centre=schmidt_purity(f_centre), P_modulus=schmidt_purity(np.abs(f)), P_model=r.P_model,
                         clipped=int(clipped)))
    out = pd.DataFrame(rows)
    out["d_entrance"] = out.P_entrance - out.P_model
    out["d_centre"] = out.P_centre - out.P_model
    out.to_csv(atlas_dir() / "pump_chirp_check.csv", index=False)
    print("points:", len(out), " max |P_entrance - P_csv| =", float((out.P_entrance - out.P_csv).abs().max()))
    print(out.groupby("cond")[["d_entrance", "d_centre"]].agg(["median", "min", "max", "count"]).round(4).to_string())
    print("pump FWHM (nm): min %.2f, max %.2f; share within 5-15 nm: %.0f %%"
          % (out.fwhm_nm.min(), out.fwhm_nm.max(), 100 * out.fwhm_nm.between(5, 15).mean()))


if __name__ == "__main__":
    main()
