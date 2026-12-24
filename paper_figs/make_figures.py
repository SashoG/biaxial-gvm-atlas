"""Figures 1-5 and S1 of the paper, as PDF and PNG (Fig. 6: focused/make_figure_curves.py).

Usage: python make_figures.py [1 2 3 4 5 S1]      (default: all)

Reads only results that are already in ``<results>/atlas`` (it unpacks atlas_raw_csv.zip if the raw atlas files
are missing); Figs. 1, 2, 3 and 5 also recompute a few points with t1cat. Writes to ``figures/``
(or ``$T1_FIG_OUT``).

Style: categorical colours of the dataviz reference palette (slots 1-3, validated for all pairs, light mode) for the
three GVM conditions and its blue sequential ramp; text in neutral inks; markers give a second encoding channel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas"))   # code/atlas/: table5_cband
sys.path.insert(0, str(Path(__file__).resolve().parent))          # code/paper_figs/: purity_scaling
from t1cat.paths import single_thread_blas, results_dir, figures_dir, atlas_csv
single_thread_blas()                                              # before numpy is imported
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from t1cat.atlas import describe_direction, direction_vectors, newton_2d, pm_gvm_residual
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.materials import REGISTRY

RES = str(results_dir())
OUT = str(figures_dir())
os.makedirs(OUT, exist_ok=True)


def _ensure_raw_atlas():
    """The raw atlas CSV files are distributed as results/atlas/atlas_raw_csv.zip; unpack it on first use."""
    import zipfile
    adir = Path(RES) / "atlas"
    z = adir / "atlas_raw_csv.zip"
    if not (adir / "CTA__II_fsf.csv").exists() and z.exists():
        print("unpacking", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(adir)


_ensure_raw_atlas()

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
COND_COL = {"g_s": "#257de0", "g_i": "#f47230", "g_sym": "#00b894"}
COND_LAB = {"g_s": r"$k_p'=k_s'$", "g_i": r"$k_p'=k_i'$", "g_sym": r"$k_p'=(k_s'+k_i')/2$"}
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SEQW = LinearSegmentedColormap.from_list("blue_seq_w", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
HOT = "#b5480f"                     # the highlighted line of Fig. 1
CBAND = (1.530, 1.565)
CRYST = ["KTP", "RTP", "KTA", "RTA", "CTA", "LBO", "BiBO", "YCOB"]
MM = 1 / 25.4
W1, W2 = 90 * MM, 140 * MM          # W2 = text width of the elsarticle preprint (390 pt), so fonts print at size

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
})


def save(fig, name):
    """Write ``fig`` as <OUT>/<name>.pdf and .png (300 dpi) and close it."""
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote", name)


def atlas(m, inter="II_fsf"):
    """Raw atlas of data set ``m`` and interaction ``inter``."""
    return pd.read_csv(atlas_csv(m, inter))


PC = None          # plane_curves.csv, read on first use
def plane(m, inter, cond):
    """Principal-plane curves (plane_curves.csv) of one data set, interaction and GVM condition."""
    global PC
    if PC is None:
        PC = pd.read_csv(f"{RES}/atlas/plane_curves.csv")
    return PC[(PC.material == m) & (PC.inter == inter) & (PC.cond == cond)]


def plot_plane_curves(ax, m, inter, cond, color, lw=0.9, label=False):
    """Draw the principal-plane curves as lines, one line per branch."""
    for pl, g in plane(m, inter, cond).groupby("plane"):
        g = g.sort_values("angle")
        # split at jumps so separate branches are not joined
        br = np.cumsum(np.r_[0, (np.abs(np.diff(g.ls)) + np.abs(np.diff(g.li))) > 0.15])
        for _, gg in g.groupby(br):
            ax.plot(gg.ls, gg.li, color=color, lw=lw, solid_capstyle="round")


def dense_plane_curves(m, cond, coarse, li_range, step=0.002):
    """Principal-plane PM+GVM curves of type II traced exactly on a fine idler grid (Fig. 1b). The coarse curves of
    plane_curves.csv (20-nm grid) leave a visible gap where the band edge passes from the xz to the xy plane through
    the x axis; here each plane is solved by Newton from the nearest coarse point, and the x-axis point (theta = 90,
    phi = 0) closes both curves."""
    from t1cat.materials import REGISTRY
    from t1cat.gvm import INTERACTIONS
    from t1cat.atlas import solve_fixed_cut
    from table5_cband import solve_in_plane
    mat, modes = REGISTRY[m], INTERACTIONS["II_fsf"]
    rows = []
    for pl, g in coarse.groupby("plane"):
        for li in np.arange(li_range[0], li_range[1] + 1e-9, step):
            k = (g.li - li).abs().idxmin()
            if abs(g.li[k] - li) > 0.03:
                continue
            try:
                a, ls = solve_in_plane(mat, "li", li, pl, g.angle[k], g.ls[k])
            except RuntimeError:
                continue
            if -1e-6 <= a <= 90 + 1e-6 and abs(ls - g.ls[k]) < 0.06:
                rows.append(dict(plane=pl, ls=ls, li=li, angle=a))
    x = solve_fixed_cut(mat, modes, cond, 90.0, 0.0, 1.60, 1.56)      # x axis: common end of the xz and xy curves
    if x is not None:
        rows += [dict(plane=pl, ls=x[0], li=x[1], angle=a) for pl, a in (("xz", 90.0), ("xy", 0.0))]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Fig. 1: curve -> band (CTA, type II, k_p'=k_s')
def constant_idler_line(mat, li, theta0, ls0, step=1.0):
    """Directions with PM and k_p'=k_s' at a fixed idler wavelength: rows (phi, theta, ls) from the yz plane (phi = 90)
    to the xz plane (phi = 0) or the xy plane (theta = 90). Newton continuation in phi, and in theta above 80 deg,
    where the line turns towards the xy plane."""
    modes = INTERACTIONS["II_fsf"]

    def solve(free, fixed, x):
        def res(v):
            th, ph = (v[0], fixed) if free == "theta" else (fixed, v[0])
            return pm_gvm_residual(mat, modes, "g_s", pump_wavelength(v[1], li), v[1], li,
                                   direction_vectors(np.array(th), np.array(ph)).ravel())
        x, ok = newton_2d(res, x, (1e-3, 1e-6), (3.0, 0.02), 1e-5, 40)
        assert ok, (li, free, fixed)
        return x

    out, x = [], np.array([theta0, ls0])
    for phi in np.arange(90.0, -1e-9, -step):
        x = solve("theta", phi, x)
        out.append((phi, x[0], x[1]))
        if x[0] > 80:
            break
    if out[-1][1] > 80 and phi > 0:
        y = np.array([phi, x[1]])
        for theta in np.append(np.arange(np.ceil(x[0]), 90.0, step), 90.0):
            y = solve("phi", theta, y)
            if y[0] < 0:
                break
            out.append((y[0], theta, y[1]))
    return np.array(out)


def fig1():
    """CTA type II, k_p'=k_s': lines of constant idler wavelength among the directions (a) and in the band (b)."""
    m, cond = "CTA", "g_s"
    yz = plane(m, "II_fsf", cond); yz = yz[yz.plane == "yz"].sort_values("li")
    t5 = pd.read_csv(f"{RES}/atlas/table5_points.csv"); t5 = t5[t5.material == m]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 57 * MM), gridspec_kw=dict(wspace=0.52))
    norm = plt.Normalize(1.10, 2.6)
    for li in (1.35, 1.45, 1.5471, 1.65, 1.80, 2.00, 2.40, 3.10):
        g = constant_idler_line(REGISTRY[m], li, np.interp(li, yz.li, yz.angle), np.interp(li, yz.li, yz.ls))
        hot = li == 1.5471
        c = HOT if hot else SEQ(norm(li)); lw = 2.0 if hot else 1.1
        a.plot(g[:, 0], g[:, 1], color=c, lw=lw, solid_capstyle="round", zorder=4 if hot else 3)
        a.annotate("1.547" if hot else f"{li:.2f}", (g[0, 0], g[0, 1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                   va="center", color=c if hot else INK2, annotation_clip=False, fontweight="bold" if hot else "normal")
        b.plot([g[:, 2].min(), g[:, 2].max()], [li, li], color=c, lw=lw, solid_capstyle="butt", zorder=4 if hot else 3)
    a.text(92, 84, r"$\lambda_i$ (µm)", fontsize=7, color=INK2)
    a.set_xlim(0, 90); a.set_ylim(30, 90); a.set_xticks([0, 30, 60, 90])
    a.set_xlabel(r"azimuth $\varphi$ (deg)"); a.set_ylabel(r"polar angle $\theta$ (deg)")
    a.spines["right"].set_visible(True); a.spines["top"].set_visible(True)
    a.set_title("(a) directions with PM and GVM", loc="left", pad=8)
    a.text(2, 31, "left edge: $xz$\ntop edge: $xy$\nright edge: $yz$", fontsize=7, color=INK2, va="bottom")
    X0, X1, Y0, Y1 = 1.30, 1.75, 1.30, 2.05
    fine = dense_plane_curves(m, cond, plane(m, "II_fsf", cond), (1.27, 2.07))
    e = {p: g.sort_values("li") for p, g in fine.groupby("plane")}
    right = pd.concat([e["xy"], e["xz"]]).sort_values("li")
    y = np.linspace(Y0, Y1, 300)
    b.fill_betweenx(y, np.interp(y, e["yz"].li, e["yz"].ls), np.interp(y, right.li, right.ls), color="#e8f1fd", lw=0, zorder=1)
    for p, off, li in (("yz", (-14, -4), 1.72), ("xz", (6, 0), 1.80), ("xy", (6, 0), 1.44)):
        g = e[p]; b.plot(g.ls, g.li, color=INK, lw=1.0, zorder=5)
        b.annotate(f"${p}$", (np.interp(li, g.li, g.ls), li), xytext=off, textcoords="offset points", fontsize=8, va="center")
    lo, hi = t5.ls.min(), t5.ls.max()
    b.annotate(f"{lo:.3f}", (lo, 1.5471), xytext=(-5, 0), textcoords="offset points", fontsize=7, ha="right", va="center", color=HOT)
    b.annotate(f"{hi:.3f}", (hi, 1.5471), xytext=(7, 0), textcoords="offset points", fontsize=7, ha="left", va="center", color=HOT)
    b.axhspan(*CBAND, color=GRID, lw=0, zorder=0)
    b.text(1.745, 1.571, "C band", fontsize=7, color=INK2, ha="right", va="bottom")
    b.set_xlim(X0, X1); b.set_ylim(Y0, Y1); b.set_xticks(np.arange(1.3, 1.76, 0.1))
    b.set_xlabel(r"$\lambda_s$ (slow, µm)"); b.set_ylabel(r"$\lambda_i$ (fast, µm)")
    b.set_title("(b) the same lines in wavelength", loc="left", pad=8)
    save(fig, "fig1_curve_to_band_CTA")


# ------------------------------------------------------------------ Fig. 2: atlas, type II, 8 crystals
LS_PLANE = {"xz": "-", "yz": (0, (3.2, 1.6)), "xy": (0, (0.9, 1.2))}
ZOOM = (1.42, 1.74, 1.18, 1.80)            # ls0, ls1, li0, li1 of the telecom zoom


def atlas_panel(ax, m, ylab, xlab, absorb=False):
    """One crystal of the type-II atlas. ``absorb``: shade the wavelengths beyond 2.6 um (LBO, BiBO and YCOB only;
    the KTP isomorphs are transparent to 4.5-5.3 um)."""
    d = atlas(m)
    if absorb:
        ax.axhspan(2.6, 3.6, color="#f2f2f2", lw=0, zorder=-2); ax.axvspan(2.6, 3.6, color="#f2f2f2", lw=0, zorder=-2)
    for f in (ax.axhspan, ax.axvspan):
        f(*CBAND, color="#cfcfcf", lw=0, zorder=0)
    for cond in ("g_sym", "g_i", "g_s"):
        dd = d[d.cond == cond]
        ax.scatter(dd.ls, dd.li, s=1.0, lw=0, color=COND_COL[cond], rasterized=True)
        plot_plane_curves(ax, m, "II_fsf", cond, COND_COL[cond], lw=0.9)
    ax.plot([0.5, 3.6], [0.5, 3.6], color=INK2, lw=0.5, ls=":")
    ax.set_xlim(0.5, 3.6); ax.set_ylim(0.5, 3.6); ax.set_xticks([1, 2, 3]); ax.set_yticks([1, 2, 3])
    ax.set_title(m, fontweight="bold", pad=3)
    if ylab: ax.set_ylabel(r"$\lambda_i$ (fast, µm)")
    else: ax.tick_params(labelleft=False)
    if xlab: ax.set_xlabel(r"$\lambda_s$ (slow, µm)")


def zoom_panel(ax, m, t5, first):
    x0, x1, y0, y1 = ZOOM
    c = dense_plane_curves(m, "g_s", plane(m, "II_fsf", "g_s"), (y0 - 0.05, y1 + 0.05), step=0.005)
    e = {p: g.sort_values("li") for p, g in c.groupby("plane")}
    y = np.linspace(max(y0, e["yz"].li.min()), y1, 300)          # the CTA band ends at 1.25 um (Sellmeier range)
    right = pd.concat([e[p] for p in ("xy", "xz") if p in e]).sort_values("li") if m == "CTA" else e["xz"]
    ax.axhspan(*CBAND, color="#cfcfcf", lw=0, zorder=0); ax.axvspan(*CBAND, color="#cfcfcf", lw=0, zorder=0)
    ax.fill_betweenx(y, np.interp(y, e["yz"].li, e["yz"].ls), np.interp(y, right.li, right.ls), color="#a9cdf7", lw=0, zorder=1)
    for p, g in e.items():
        if m != "CTA" and p == "xy": continue
        ax.plot(g.ls, g.li, color=COND_COL["g_s"], lw=1.3, ls=LS_PLANE[p], zorder=3)
    s = t5[t5.material == m]
    q = s[s.edge != "off"].sort_values("ls" if s.fixed.iloc[0] == "li" else "li")
    ax.plot(q.ls, q.li, color=INK, lw=1.6, zorder=5, solid_capstyle="butt")
    ax.plot(s.ls, s.li, "o", ms=4.2, color="white", mec=INK, mew=0.9, zorder=6)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([1.5, 1.6, 1.7]); ax.set_yticks([1.2, 1.4, 1.6, 1.8])
    for sp in ax.spines.values(): sp.set_visible(True)
    ax.set_xlabel(r"$\lambda_s$ (slow, µm)")
    if first: ax.set_ylabel(r"$\lambda_i$ (fast, µm)")
    else: ax.tick_params(labelleft=False)
    return q


def fig2():
    """Type-II atlas of the eight crystals and a zoom on the telecom part of the pump-signal bands (sources of Table 3)."""
    t5 = pd.read_csv(f"{RES}/atlas/table5_points.csv")
    fig = plt.figure(figsize=(W2, 150 * MM))
    L, R, G = 0.085, 0.995, 0.016
    w = (R - L - 4 * G) / 5
    X = [L + i * (w + G) for i in range(5)]
    h1, h2, h3 = 0.200, 0.215, 0.200
    y1, y2, y3 = 0.735, 0.405, 0.070
    iso = ["KTP", "RTP", "KTA", "RTA", "CTA"]
    for i, m in enumerate(iso):
        a = fig.add_axes([X[i], y1, w, h1]); atlas_panel(a, m, i == 0, True)
        z = fig.add_axes([X[i], y2, w, h2]); q = zoom_panel(z, m, t5, i == 0)
        x0, x1, yy0, yy1 = ZOOM
        a.add_patch(plt.Rectangle((x0, yy0), x1 - x0, yy1 - yy0, fill=False, ec=INK, lw=0.8, zorder=7))
        lo, hi = (q.ls if q.fixed.iloc[0] == "li" else q.li).agg(["min", "max"])
        z.text(0.96, 0.965, f"{lo:.3f}–\n{hi:.3f}", transform=z.transAxes, fontsize=7, va="top", ha="right", linespacing=1.1)
    for i, m in enumerate(["LBO", "BiBO", "YCOB"]):
        atlas_panel(fig.add_axes([X[i], y3, w, h3]), m, i == 0, True, absorb=True)
    fig.text(0, 0.992, "(a) KTP isomorphs", fontsize=8, va="top")
    fig.text(0, y2 + h2 + 0.032, "(b) boxes of (a) enlarged", fontsize=8, va="top")
    fig.text(0, y3 + h3 + 0.052, "(c) other crystals", fontsize=8, va="top")
    P = lambda c: plt.Rectangle((0, 0), 1, 1, color=c, lw=0)
    Ln = lambda **k: plt.Line2D([], [], **k)
    B = COND_COL["g_s"]

    def key(items, x, y, **kw):
        fig.legend([a for a, _ in items], [b for _, b in items], loc="upper left", bbox_to_anchor=(x, y), frameon=False,
                   fontsize=7, borderaxespad=0, borderpad=0, handletextpad=0.5, **kw)

    key([(Ln(color=COND_COL[c], lw=3.5), COND_LAB[c]) for c in ("g_s", "g_i", "g_sym")], 0.40, 0.995, ncol=3, columnspacing=1.8, handlelength=1.8)
    key([(Ln(color=B, lw=1.3, ls=LS_PLANE[q]), f"${q}$ edge") for q in ("xz", "yz", "xy")]
        + [(Ln(color=INK, lw=1.6, marker="o", ms=4.2, mfc="white", mew=0.9), "telecom sources")], 0.40, y2 + h2 + 0.031, ncol=4, columnspacing=1.2, handlelength=2.0)
    key([(P("#cfcfcf"), "C band (1.530–1.565 µm)"), (P("#f2f2f2"), "beyond 2.6 µm (absorption)"), (Ln(color=INK2, lw=0.8, ls=":"), r"$\lambda_s=\lambda_i$")],
        X[3], y3 + h3, labelspacing=0.6, handlelength=1.8)
    save(fig, "fig2_atlas_typeII")


# ------------------------------------------------------------------ Fig. 3: largest d_eff and the walk-off there
ISO = {"KTP": "#0e3d7e", "RTP": "#257de0", "KTA": "#00906f", "RTA": "#b5480f", "CTA": "#c2185b"}   # the KTP isomorphs


def fig3():
    """Largest |d_eff| over the azimuth at each idler wavelength, and the walk-off at that direction.

    Reads band_maximum.csv, the maxima on the exact solution curves (band_maximum.py). A line is broken where the maximum
    jumps between two distant directions."""
    t5 = pd.read_csv(f"{RES}/atlas/table5_points.csv")
    t = pd.read_csv(f"{RES}/atlas/band_maximum.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 57 * MM), gridspec_kw=dict(wspace=0.28))
    for m in CRYST:
        g = t[t.material == m].sort_values("li")
        v = direction_vectors(g.theta.values, g.phi.values)
        jump = np.flatnonzero(np.sum(v[:, 1:] * v[:, :-1], axis=0) < np.cos(np.radians(10))) + 1
        li, y = np.insert(g.li.values, jump, np.nan), {k: np.insert(g[k].values, jump, np.nan) for k in ("deff", "rho_max")}
        ls = {"LBO": (0, (1, 1.2)), "BiBO": (0, (4, 1.5)), "YCOB": (0, (5, 1.5, 1, 1.5)), "RTA": (0, (5, 1))}.get(m, "-"); c = ISO.get(m, INK2)
        s = t5[(t5.material == m) & t5.edge.isin(["xz", "xy"])]
        for ax, k in zip(axs, ("deff", "rho_max")):
            ax.plot(li, y[k], color=c, lw=1.4 if m in ISO else 1.0, ls=ls, label=m)
            ax.plot(s.li, s[k], "o", ms=4.5, color=c, mec="white", mew=0.6, zorder=5)
    for ax in axs:
        ax.axvspan(*CBAND, color=GRID, lw=0, zorder=0); ax.set_xlim(0.5, 3.6); ax.set_ylim(0, None)
        ax.set_xlabel(r"$\lambda_i$ (fast, µm)")
    axs[0].set_ylabel(r"largest $|d_\mathrm{eff}|$ (pm/V)"); axs[1].set_ylabel(r"walk-off there (mrad)")
    axs[0].set_title("(a) nonlinearity", loc="left"); axs[1].set_title("(b) walk-off", loc="left")
    h, l = axs[1].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", lw=0, ms=4.5, color=INK2)); l.append("telecom sources")
    axs[1].legend(h, l, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig3_deff_walkoff")


# ------------------------------------------------------------------ Fig. 4: purity against |D| and beta
def fig4():
    """Optimised P_6sigma of the type-II asymmetric-GVM points against |D| and against beta, with the model curve.

    Also writes the plotted points to <results>/atlas/purity_scaling.csv. The model curve takes about half a minute.
    """
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    import purity_scaling as ps
    t, v = ps.band_points(), ps.length_points()
    beta = np.logspace(np.log10(1.1e-4), np.log10(5e-2), 15)
    loss = 1 - ps.model_curve(beta)
    inside = (t.beta >= beta[0]) & (t.beta <= beta[-1])
    t["P_model"] = np.where(inside, 1 - np.exp(np.interp(np.log(t.beta), np.log(beta), np.log(loss))), np.nan)
    t.to_csv(f"{RES}/atlas/purity_scaling.csv", index=False)

    marker, size = {"g_s": "o", "g_i": "D"}, {"g_s": 3.4, "g_i": 3.0}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 68 * MM), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, key in zip(axs, ("D_other", "beta")):
        for c in ("g_i", "g_s"):
            q = t[t.cond == c]
            for cut, face, z in ((1, "white", 2), (0, COND_COL[c], 3)):     # open symbols: clipped 6-sigma window
                r = q[q.clipped6 == cut]
                ax.plot(r[key], 1 - r.P_6sig, marker[c], ms=size[c], mfc=face, mec=COND_COL[c], mew=0.7, ls="", zorder=z)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axs[1].plot(beta, loss, "-", color=INK, lw=1.0, zorder=4)
    axs[1].plot(v.beta, 1 - v.P_6sig, "x", color=INK, ms=4, mew=0.9, zorder=5)
    for r in t[(t.material == "KTP") & (t.cond == "g_s") & (t.D_other < 80)].itertuples():
        axs[1].annotate(f"KTP, {r.li:.2f} \u00b5m", (r.beta, 1 - r.P_6sig), xytext=(0, -5), textcoords="offset points",
                        ha="center", va="top", fontsize=7, color=INK2, bbox=dict(fc="white", ec="none", pad=0.6), zorder=1)
    ticks = [0.98, 0.95, 0.9, 0.8, 0.6, 0.4]
    axs[0].set_ylim(0.8, 0.016)                                             # logarithmic in 1 - P, P increases upwards
    axs[0].yaxis.set_major_locator(FixedLocator([1 - p for p in ticks]))
    axs[0].yaxis.set_major_formatter(FixedFormatter([f"{p:.2f}" for p in ticks]))
    axs[0].yaxis.set_minor_locator(NullLocator())
    axs[1].tick_params(labelleft=False)
    axs[0].set_xlim(18, 560); axs[1].set_xlim(9e-5, 0.35)
    axs[0].xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 500]))
    axs[0].xaxis.set_major_formatter(FixedFormatter(["20", "50", "100", "200", "500"]))
    axs[0].set_ylabel(r"optimized purity $P_{6\sigma}$")
    axs[0].set_xlabel(r"residual mismatch $|D|$ (fs/mm)")
    axs[1].set_xlabel(r"scaled dispersion $\beta=|k_p''-k_\mathrm{b}''|/(LD^2)$")
    for ax, letter in zip(axs, "ab"):
        ax.text(0.0, 1.03, f"({letter})", transform=ax.transAxes, va="bottom")
    line = plt.Line2D
    handles = [line([], [], marker=marker[c], ls="", ms=3.6, color=COND_COL[c], label=COND_LAB[c]) for c in ("g_s", "g_i")]
    handles += [line([], [], marker="o", ls="", ms=3.6, mfc="white", mec=INK2, mew=0.7, label="window cut by data range"),
                line([], [], marker="x", ls="", ms=4, color=INK, mew=0.9, label="$L=5$\u201330 mm"),
                line([], [], color=INK, lw=1, label="model")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.97),
               handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig4_purity_scaling")


# ------------------------------------------------------------------ Fig. 5: JSA of the CTA C-band point
def fig5():
    """Joint spectral intensity (dB) of the CTA C-band source, unfiltered and with a 90 % filter on the narrow arm."""
    floor_dB, half_width_nm = -30.0, 22.0
    from t1cat.materials import REGISTRY
    from t1cat.gvm import INTERACTIONS
    from t1cat.atlas import direction_vectors
    from t1cat import jsa as J
    r = pd.read_csv(f"{RES}/atlas/purity_cband.csv")
    r = r[(r.material == "CTA") & (r.cond == "g_s") & (np.abs(r.li - 1.5471) < 1e-3)].iloc[0]
    mat, modes = REGISTRY["CTA"], INTERACTIONS["II_fsf"]
    s = direction_vectors(np.array(r.theta), np.array(r.phi)).ravel()
    wp0, ws0, wi0 = (2 * np.pi * J.C / (l * 1e-6) for l in (r.lp, r.ls, r.li))
    fw = J.fw_from_nm(r.fwhm_nm, r.lp); sig = J.sigma_of(fw)
    L = r.L_mm * 1e-3
    narrow = 2 * np.pi / (L * r.D_other * 1e-15)
    ws, wi, _ = J.axes(mat, ws0, wi0, 6 * sig, min(1e12, narrow / 12))
    f = J.jsa(mat, s, modes, wp0, ws, wi, L, fw)
    P = J.schmidt_purity(f)
    pf, fwf, hax = J.filtered_purity(f, ws, wi, ws0, wi0, fw, 0.9)
    # display: the purity grid is square in frequency and resolves the narrow arm with only a few pixels, so the
    # JSI is recomputed on a separate fine grid. Idler: +-half_width_nm, which shows the side lobes of the sinc;
    # signal: the region where the intensity is above the floor. P values above come from the purity grid.
    ls_nm = 2 * np.pi * J.C / ws * 1e9
    I0 = np.abs(f) ** 2; I0 /= I0.max()
    ii = np.where(I0.max(axis=1) > 10 ** (floor_dB / 10))[0]
    ylim = np.array([ls_nm[ii].min(), ls_nm[ii].max()]); xlim = r.li * 1e3 + np.array([-1, 1]) * half_width_nm
    ws_d = 2 * np.pi * J.C / (np.linspace(ylim[1], ylim[0], 700) * 1e-9)
    wi_d = 2 * np.pi * J.C / (np.linspace(xlim[1], xlim[0], 900) * 1e-9)
    fd = J.jsa(mat, s, modes, wp0, ws_d, wi_d, L, fw)
    ax_hd, w0d = (ws_d, ws0) if hax == 0 else (wi_d, wi0)
    gd = np.exp(-(ax_hd - w0d) ** 2 / (2 * J.sigma_of(fwf) ** 2))
    ffd = fd * (gd[:, None] if hax == 0 else gd[None, :])
    lsd, lid = 2 * np.pi * J.C / ws_d * 1e9, 2 * np.pi * J.C / wi_d * 1e9
    fig, axs = plt.subplots(1, 2, figsize=(W2, 64 * MM), gridspec_kw=dict(wspace=0.35))
    for ax, F, title in zip(axs, (fd, ffd), (f"(a) unfiltered, $P_{{6\\sigma}}$ = {P:.3f}", f"(b) 90 % filter on the idler, $P_{{T90}}$ = {pf:.3f}")):
        I = np.abs(F) ** 2; I /= I.max()
        I_dB = 10 * np.log10(np.maximum(I, 10 ** (floor_dB / 10)))
        qm = ax.pcolormesh(lid, lsd, I_dB, cmap=SEQW, shading="gouraud", rasterized=True, vmin=floor_dB, vmax=0)
        ax.set_xlabel(r"idler $\lambda_i$ (fast, nm)"); ax.set_ylabel(r"signal $\lambda_s$ (slow, nm)")
        ax.set_title(title, loc="left")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    cb = fig.colorbar(qm, ax=axs, fraction=0.025, pad=0.02); cb.set_label("joint spectral intensity (dB)", fontsize=7)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=6.5)
    save(fig, "fig5_jsa_CTA_cband")
    return dict(P=P, P_T90=pf)


# ------------------------------------------------------------------ Fig. S1: cut tolerance
def figS1():
    """Cut tolerance: wavelength shift of the k_p'=k_s' pairs per degree of the polar and of the azimuthal cut angle."""
    t = pd.read_csv(f"{RES}/atlas/cut_tolerance.csv")
    t["o"] = t.material.map({m: k for k, m in enumerate(CRYST)}); t = t.dropna(subset=["o"]).sort_values(["o", "ls"]).reset_index(drop=True)
    y = -np.arange(len(t)) - 0.5 * t.o.values
    dth, dph = np.hypot(t.dls_dth, t.dli_dth), np.hypot(t.dls_dph, t.dli_dph)
    fig, bx = plt.subplots(figsize=(W1, 68 * MM))
    bx.hlines(y, np.minimum(dth, dph), np.maximum(dth, dph), color="#c9c9c9", lw=1.2, zorder=0)
    bx.plot(dth, y, "o", ms=4.5, color=INK, label=r"polar angle $\theta$")
    bx.plot(dph, y, "s", ms=4.2, color=INK, mfc="white", label=r"azimuth $\varphi$")
    bx.set_xscale("log"); bx.set_xlim(0.7, 200); bx.set_xticks([1, 10, 100]); bx.set_xticklabels(["1", "10", "100"])
    bx.set_xlabel("wavelength shift per degree of cut error (nm/deg)")
    bx.set_yticks(y); bx.set_yticklabels([f"{m}  {np.floor(a * 1e3 + .5) / 1e3:.3f}/{np.floor(b * 1e3 + .5) / 1e3:.3f}" for m, a, b in zip(t.material, t.ls, t.li)], fontsize=7)
    bx.grid(axis="x", color=GRID, lw=0.5); bx.set_axisbelow(True)
    bx.legend(loc="upper center", bbox_to_anchor=(0.4, -0.15), ncol=2, frameon=False)
    save(fig, "figS1_cut_tolerance")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "S1"]
    for w in which:
        out = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "S1": figS1}[w]()
        if out:
            print(out)
