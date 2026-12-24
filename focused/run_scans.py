"""Scans of the three waists for the paper (Sec. 7 and Sec. S8). About 20 min on 4 cores.
Writes results/focused/focus_scan_*.csv, focus_front_*.csv and focus_design_points.csv.   Run:  python run_scans.py"""
import sources                      # first: sets the import path of t1cat
from t1cat.paths import focused_dir

import numpy as np
import pandas as pd

OUT = focused_dir()
lg = lambda a, b, n: np.round(np.geomspace(a, b, n), 1) * 1e-6
COLS = ["w_p_um", "w_s_um", "w_i_um", "R_c", "eta_s", "eta_i", "eta_sym", "purity", "fwhm_s_nm", "fwhm_i_nm", "idler_shift_nm"]


def pareto(g, x="eta_sym", y="R_c"):
    """Upper envelope: the points with the largest y at or above each x."""
    g = g.sort_values(x, ascending=False); best = -1; keep = []
    for i, r in g.iterrows():
        if r[y] > best:
            keep.append(i); best = r[y]
    return g.loc[keep]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cases = [("CTA_xy_walkoff", dict(name="CTA", edge="xy"), lg(20, 400, 10), lg(20, 200, 12)),
             ("CTA_xy_nowalkoff", dict(name="CTA", edge="xy", walkoff=False), lg(20, 400, 10), lg(20, 200, 12)),
             ("KTP_xz_walkoff", dict(name="KTP", edge="xz"), lg(30, 1500, 10), lg(30, 1500, 12)),
             ("KTP_xz_nowalkoff", dict(name="KTP", edge="xz", walkoff=False), lg(30, 1500, 10), lg(30, 1500, 12)),
             ("KTP_xz_walkoff_L3mm", dict(name="KTP", edge="xz", L=3e-3, fwhm_nm=17.5), lg(20, 800, 10), lg(20, 500, 11))]
    rows = []
    for tag, base, wps, wcs in cases:
        df = sources.scan([dict(base, w_p=a, w_s=b, w_i=c) for a in wps for b in wcs for c in wcs])
        df["eta_sym"] = np.sqrt(df.eta_s * df.eta_i)
        df.to_csv(OUT / f"focus_scan_{tag}.csv", index=False)
        pareto(df).to_csv(OUT / f"focus_front_{tag}.csv", index=False)
        for thr in (0.0, 0.8, 0.9, 0.95):
            ok = df[df.eta_sym >= thr]
            rows.append(dict(case=tag, eta_min=thr, **(ok.loc[ok.R_c.idxmax()][COLS].to_dict() if len(ok) else {})))
        print(tag, len(df), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "focus_design_points.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
