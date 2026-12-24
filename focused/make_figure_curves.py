"""Fig. 6 of the paper (focused sources), from the continuous optima in results/focused/ (no grid scan).
Run:  python make_figure_curves.py     (after optimize.py, optimize.py figure and optimize.py curves)"""
from optimize import solved          # first: sets the import path of t1cat
from t1cat.paths import figures_dir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = figures_dir()
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
BLUE, ORANGE = "#1f5fa8", "#b5541c"
TABLE = (0.80, 0.90, 0.95)                      # heralding efficiencies quoted in the tables: markers only there
XMIN = 0.75
# label, case, beams, colour, line style, marker
curves = [("CTA $xy$, 10 mm (2 mrad)", "CTA_xy_walkoff", "round", BLUE, "-", "o"),
          ("CTA $xy$, walk-off set to zero", "CTA_xy_nowalkoff", "round", BLUE, "--", None),
          ("KTP $xz$, 10 mm (46 mrad), round beams", "KTP_xz_walkoff", "round", ORANGE, "-", "s"),
          ("KTP $xz$, 10 mm, elliptical beams", "KTP_xz_walkoff", "elliptical", ORANGE, "-.", "D"),
          ("KTP $xz$, 3 mm, round beams", "KTP_xz_walkoff_L3mm", "round", ORANGE, ":", "^")]

done = solved()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.08, 3.1), layout="constrained")
for label, case, beams, colour, ls, marker in curves:
    g = done[(done.case == case) & (done.beams == beams) & (done.eta_min >= XMIN - 1e-9)].sort_values("eta_sym")
    quoted = g[np.isclose(g.eta_min.to_numpy()[:, None], TABLE).any(axis=1)]
    for ax, column in ((ax1, "R_c"), (ax2, "purity")):
        ax.plot(g.eta_sym, g[column], color=colour, ls=ls, lw=1.4, label=label if ax is ax1 and marker is None else None)
        if marker:
            ax.plot(quoted.eta_sym, quoted[column], ls="none", marker=marker, ms=4.5, mew=0.9, mec=colour,
                    mfc="white" if beams == "elliptical" or "L3mm" in case else colour, zorder=3)
    if marker:                                  # legend entry with line and marker together
        ax1.plot([], [], color=colour, ls=ls, lw=1.4, marker=marker, ms=4.5, mew=0.9, mec=colour,
                 mfc="white" if beams == "elliptical" or "L3mm" in case else colour, label=label)
ax1.set_yscale("log"); ax1.set_ylim(150, 4e5)
ax1.set_yticks([1e3, 1e4, 1e5]); ax1.set_yticklabels(["1k", "10k", "100k"])
ax1.set_ylabel("Collected pairs (s$^{-1}$ mW$^{-1}$)"); ax2.set_ylabel("Purity of the collected pairs")
ax2.set_ylim(0.91, 0.98)
for ax, letter in ((ax1, "a"), (ax2, "b")):
    ax.set_xlabel(r"Heralding efficiency $\sqrt{\eta_s\eta_i}$"); ax.set_xlim(0.74, 0.98)
    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95])
    ax.grid(True, lw=0.3, color="0.85"); ax.set_axisbelow(True)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.legend(loc="outside lower center", ncols=3)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig6_focused_sources.{ext}")
