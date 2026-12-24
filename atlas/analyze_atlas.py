"""Atlas analysis: coverage metrics, Sellmeier uncertainty, principal-plane curves, C-band partners and figures.

Reads the raw atlas files written by run_atlas.py and writes to ``<results>/atlas``:
    summary_metrics.csv      coverage of the (ls, li) domain, distance from the planes, d_eff, telecom pairs (Sec. 4.1)
    summary_uncertainty.csv  agreement of the bands between the main and the alternative Sellmeier sets (Sec. 6)
    plane_curves.csv         principal-plane PM + GVM curves on a 20-nm grid (computed once, then reused)
    summary_cband.csv        partners of a C-band photon: off-plane intervals vs in-plane points
    fig_<crystal>.png        overview figure of each crystal (internal; the paper figures are in paper_figs/)

Also imported by other scripts for ``load_atlas``, ``domain_size`` and ``partner_ranges``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/: settings
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from t1cat.materials import REGISTRY
from t1cat.paths import atlas_dir, atlas_csv, file_tag, worker_count
from settings import MAIN, ALT_OF, ATLAS_STEP, CBAND, CBAND_PICK, CONDITIONS, INTERACTIONS_SHOWN, wavelength_limits

BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
PLANE_CURVE_STEP = 0.02         # um; grid of plane_curves.csv
COND_TITLE = {"g_s": "$k_p'=k_s'$", "g_i": "$k_p'=k_i'$", "g_sym": "$k_p'=(k_s'+k_i')/2$ (EPM)"}


def load_atlas(name, interaction):
    """Raw atlas of one data set and interaction, with two derived columns:

    dplane    angular distance (deg) of the direction from the nearest principal plane (phi = 0, phi = 90, theta = 90);
    key       (i, j) index of the grid cell of (ls, li), to compare data sets pair by pair.
    """
    d = pd.read_csv(atlas_csv(name, interaction))
    d["dplane"] = np.minimum(np.minimum(d.phi, 90 - d.phi), 90 - d.theta)
    d["key"] = list(zip(np.floor(d.ls / ATLAS_STEP + 1e-6).astype(int), np.floor(d.li / ATLAS_STEP + 1e-6).astype(int)))
    return d


def domain_size(name, interaction):
    """Number of grid pairs (ls, li) that the atlas solves for this set and interaction, and the limits (lo, hi) um.

    Pairs with a pump below the Sellmeier range are excluded; type I (f,s,s) counts only li >= ls.
    """
    mat = REGISTRY[name]
    lo, hi = wavelength_limits(name)
    grid = np.round(np.arange(lo + ATLAS_STEP / 2, hi, ATLAS_STEP), 6)
    LS, LI = np.meshgrid(grid, grid, indexing="ij")
    solvable = 1 / (1 / LS + 1 / LI) >= mat.lmin
    if interaction == "I_fss":
        solvable &= LI >= LS
    return int(solvable.sum()), (lo, hi)


def _in_band(values, band):
    return (values >= band[0]) & (values <= band[1])


def coverage_metrics(name):
    """Rows of summary_metrics.csv for one data set: per interaction and GVM condition, the number and fraction of
    covered pairs, the share > 5 deg from the planes, d_eff median/max, pump range, and the C-band pairs (any
    partner, and partner < 1 um, i.e. a Si-detector herald)."""
    rows = []
    for interaction in INTERACTIONS_SHOWN:
        d = load_atlas(name, interaction)
        n_domain, _ = domain_size(name, interaction)
        for cond in CONDITIONS:
            # type I: g_i at (ls, li) equals g_s at (li, ls) and only ls <= li is stored, so g_s and g_i are
            # reported together in one row ("g_s|g_i")
            if interaction == "I_fss" and cond == "g_i":
                continue
            solutions = d[d.cond == cond]
            if interaction == "I_fss" and cond == "g_s":
                solutions = d[d.cond.isin(["g_s", "g_i"])]
            best = solutions.sort_values("deff", ascending=False).drop_duplicates("key")   # max d_eff per pair
            n_covered = len(best)
            far_from_planes = (best.dplane > 5).mean() if n_covered else np.nan

            def count_and_max_deff(select):
                b = best[select(best)]
                return (len(b), b.deff.max() if len(b) else np.nan)
            cband = count_and_max_deff(lambda b: _in_band(b.ls, CBAND) | _in_band(b.li, CBAND))
            cband_si = count_and_max_deff(lambda b: (_in_band(b.ls, CBAND) & (b.li < 1.0)) |
                                                    (_in_band(b.li, CBAND) & (b.ls < 1.0)))
            rows.append(dict(material=name, inter=interaction,
                             cond=("g_s|g_i" if interaction == "I_fss" and cond == "g_s" else cond),
                             pairs=n_covered, frac=n_covered / n_domain, off5=far_from_planes,
                             deff_med=best.deff.median() if n_covered else np.nan,
                             deff_max=best.deff.max() if n_covered else np.nan,
                             lp_range=f"{best.lp.min()*1e3:.0f}-{best.lp.max()*1e3:.0f}" if n_covered else "",
                             cband_pairs=cband[0], cband_deff=cband[1], cband_si_pairs=cband_si[0], cband_si_deff=cband_si[1]))
    return rows


def sellmeier_uncertainty(name, alt):
    """Rows of summary_uncertainty.csv: overlap (Jaccard index) of the covered pairs of the main and an alternative
    set inside their common range, and the angular shift of the solutions for the common pairs (median, 95th pct.)."""
    out = []
    for interaction in INTERACTIONS_SHOWN:
        main_atlas, alt_atlas = load_atlas(name, interaction), load_atlas(alt, interaction)
        (lo_main, hi_main), (lo_alt, hi_alt) = domain_size(name, interaction)[1], domain_size(alt, interaction)[1]
        lo, hi = max(lo_main, lo_alt), min(hi_main, hi_alt)
        pump_min = max(REGISTRY[name].lmin, REGISTRY[alt].lmin)
        inside = lambda d: d[(d.ls > lo) & (d.ls < hi) & (d.li > lo) & (d.li < hi) & (d.lp >= pump_min)]
        main_atlas, alt_atlas = inside(main_atlas), inside(alt_atlas)
        for cond in CONDITIONS:
            main_c, alt_c = main_atlas[main_atlas.cond == cond], alt_atlas[alt_atlas.cond == cond]
            keys_main, keys_alt = set(main_c.key), set(alt_c.key)
            if not keys_main and not keys_alt:
                continue
            common = keys_main & keys_alt
            # angle shift for common pairs: distance on the sphere to the nearest solution of the other set
            shifts = []
            alt_by_key = alt_c.groupby("key")
            for key, group in main_c[main_c.key.isin(common)].groupby("key"):
                alt_group = alt_by_key.get_group(key)
                for _, r in group.iterrows():
                    shifts.append(np.min(np.hypot(alt_group.theta - r.theta,
                                                  (alt_group.phi - r.phi) * np.sin(np.radians(r.theta)))))
            out.append(dict(material=name, alt=alt, inter=interaction, cond=cond, common=f"{lo:.2f}-{hi:.2f}",
                            n_main=len(keys_main), n_alt=len(keys_alt),
                            jaccard=len(common) / max(1, len(keys_main | keys_alt)),
                            dang_med=np.median(shifts) if shifts else np.nan,
                            dang_95=np.percentile(shifts, 95) if shifts else np.nan))
    return out


def _plane_curve_job(args):
    """Worker: principal-plane curves of one (set, interaction, condition, plane) on the 20-nm grid."""
    name, interaction, cond, plane = args
    from t1cat.atlas import plane_curves
    from t1cat.gvm import INTERACTIONS
    lo, hi = domain_size(name, "II_fsf")[1]
    grid = np.round(np.arange(lo + 0.005, hi, PLANE_CURVE_STEP), 6)
    return [(name, interaction, cond, plane, *point)
            for point in plane_curves(REGISTRY[name], INTERACTIONS[interaction], cond, grid, plane)]


def plane_curve_table(names):
    """plane_curves.csv (columns material, inter, cond, plane, ls, li, angle); computed only if the file is missing."""
    out = atlas_dir() / "plane_curves.csv"
    if os.path.exists(out):
        return pd.read_csv(out)
    from multiprocessing import Pool
    jobs = [(m, i, c, p) for m in names for i in INTERACTIONS_SHOWN for c in CONDITIONS for p in ("xz", "yz", "xy")]
    with Pool(worker_count()) as pool:
        rows = [row for result in pool.map(_plane_curve_job, jobs) for row in result]
    d = pd.DataFrame(rows, columns=["material", "inter", "cond", "plane", "ls", "li", "angle"])
    d.to_csv(out, index=False)
    return d


def partner_ranges(values, step=ATLAS_STEP):
    """Contiguous intervals of a set of grid wavelengths, as text "a-b; c-d" (um, 2 decimals)."""
    v = np.unique(np.round(values, 3))
    if not len(v):
        return ""
    breaks = np.where(np.diff(v) > 1.5 * step)[0]
    return "; ".join(f"{seg[0]:.2f}-{seg[-1]:.2f}" for seg in np.split(v, breaks + 1))


def cband_partner_table(names, plane_curves_table):
    """summary_cband.csv: for a photon at 1.545 or 1.555 um, the off-plane partner intervals and the in-plane partners."""
    rows = []
    for name in names:
        for interaction in INTERACTIONS_SHOWN:
            d = load_atlas(name, interaction)
            for cond in CONDITIONS:
                solutions = d[d.cond == cond]
                for arm, other in (("ls", "li"), ("li", "ls")):
                    selected = solutions[(solutions[arm] > CBAND_PICK[0]) & (solutions[arm] < CBAND_PICK[1])]
                    q = plane_curves_table[(plane_curves_table.material == name) & (plane_curves_table.inter == interaction)
                                           & (plane_curves_table.cond == cond)]
                    in_plane = q[(q[arm] > 1.535) & (q[arm] < 1.565)]
                    rows.append(dict(material=name, inter=interaction, cond=cond, cband_arm=arm,
                                     partner_offplane=partner_ranges(selected[other]),
                                     deff_max=selected.deff.max() if len(selected) else np.nan,
                                     partner_inplane=", ".join(f"{r[other]:.3f}({r.plane})" for _, r in in_plane.iterrows())))
    table = pd.DataFrame(rows)
    return table[(table.partner_offplane != "") | (table.partner_inplane != "")]


def fig_material(name, plane_curves_table=None):
    """Overview figure of one crystal: 2 interactions x 3 GVM conditions in the (ls, li) plane, colour = d_eff."""
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.2), sharex=True, sharey=True, constrained_layout=True)
    vmax = 0
    data = {}
    for interaction in INTERACTIONS_SHOWN:
        d = load_atlas(name, interaction)
        if interaction == "I_fss":  # unfold the symmetric half: (ls, li, g_s) <-> (li, ls, g_i)
            swapped = d.copy(); swapped[["ls", "li"]] = d[["li", "ls"]].values
            swapped["cond"] = d.cond.map({"g_s": "g_i", "g_i": "g_s", "g_sym": "g_sym"})
            d = pd.concat([d, swapped])
        data[interaction] = d
        vmax = max(vmax, d.deff.max())
    lo, hi = domain_size(name, "II_fsf")[1]
    plane_colour = {"xz": "#1a1a1a", "yz": "#6b6b6b", "xy": "#a0a0a0"}
    for i, interaction in enumerate(INTERACTIONS_SHOWN):
        for j, cond in enumerate(CONDITIONS):
            ax = axs[i, j]
            c = data[interaction][data[interaction].cond == cond].sort_values("deff")
            sc = ax.scatter(c.ls, c.li, c=c.deff, s=2, cmap=BLUES, vmin=0, vmax=vmax, linewidths=0, rasterized=True)
            if plane_curves_table is not None:
                for plane in ("xz", "yz", "xy"):
                    q = plane_curves_table[(plane_curves_table.material == name) & (plane_curves_table.inter == interaction)
                                           & (plane_curves_table.plane == plane)]
                    q = q[q.cond == cond]
                    ax.scatter(q.ls, q.li, s=2.5, marker="o", c=plane_colour[plane],
                               linewidths=0, label=f"{plane} plane" if (i, j) == (0, 0) else None, zorder=3)
            ax.axvspan(*CBAND, color="#efefef", zorder=-2); ax.axhspan(*CBAND, color="#efefef", zorder=-2)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            ax.set_title(f"{'type I (f,s,s)' if interaction == 'I_fss' else 'type II (f,s,f)'}: {COND_TITLE[cond]}", fontsize=9)
            ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
            if i == 1: ax.set_xlabel(r"$\lambda_s$ ($\mu$m)")
            if j == 0: ax.set_ylabel(r"$\lambda_i$ ($\mu$m)")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, c=col, label=f"{pl} plane") for pl, col in
               (("x-z", "#1a1a1a"), ("y-z", "#6b6b6b"), ("x-y", "#a0a0a0"))]
    fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False, title="in-plane solutions", title_fontsize=8)
    fig.colorbar(sc, ax=axs, shrink=0.8, label=r"max $|d_\mathrm{eff}|$ over sign variants (pm/V)")
    fig.suptitle(f"{name}: collinear PM + GVM over all directions; color = off-plane band; dots = principal planes; gray = C-band",
                 fontsize=10)
    out = atlas_dir() / f"fig_{file_tag(name)}.png"
    fig.savefig(out, dpi=160); plt.close(fig)
    return out


if __name__ == "__main__":
    names = [m for m in MAIN if os.path.exists(atlas_csv(m, "II_fsf"))]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    metrics = pd.DataFrame([row for m in names for row in coverage_metrics(m)])
    metrics.to_csv(atlas_dir() / "summary_metrics.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    uncertainty = pd.DataFrame([row for m in names for alt in ALT_OF.get(m, []) if os.path.exists(atlas_csv(alt, "II_fsf"))
                                for row in sellmeier_uncertainty(m, alt)])
    if len(uncertainty):
        uncertainty.to_csv(atlas_dir() / "summary_uncertainty.csv", index=False)
        print(uncertainty.round(3).to_string(index=False))
    plane_curves_table = plane_curve_table(names)
    cband = cband_partner_table(names, plane_curves_table)
    cband.to_csv(atlas_dir() / "summary_cband.csv", index=False)
    print(cband.round(2).to_string(index=False))
    for m in names:
        print(fig_material(m, plane_curves_table))
