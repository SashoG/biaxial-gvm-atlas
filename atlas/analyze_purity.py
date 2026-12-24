"""Summary of the purity along the bands: purity_bands_summary.csv (per data set, interaction and GVM condition)
and the small-multiples figure fig_purity_bands.png (internal; the paper figure is Fig. 4 of paper_figs/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from t1cat.paths import atlas_dir

COND_COLOUR = {"g_s": "#257de0", "g_i": "#f47230", "g_sym": "#00b894"}
COND_LABEL = {"g_s": "$k_p'=k_s'$", "g_i": "$k_p'=k_i'$", "g_sym": "EPM"}


def summary_table(d):
    """Count, D_other range, P_6sig and P_T90 (min/median/max), median P_inf and d_eff, quasi-triple points."""
    groups = d.groupby(["material", "inter", "cond"])
    return groups.agg(n=("P_6sig", "size"), D_other_min=("D_other", "min"), D_other_max=("D_other", "max"),
                      P6_min=("P_6sig", "min"), P6_med=("P_6sig", "median"), P6_max=("P_6sig", "max"),
                      PT90_min=("P_T90", "min"), PT90_med=("P_T90", "median"), PT90_max=("P_T90", "max"),
                      Pinf_med=("P_inf", "median"), deff_med=("deff", "median"),
                      n_triple=("kind", lambda k: int((k == "triple").sum()))).reset_index()


def purity_figure(d):
    """P_6sig along each band against lambda_s: one column per crystal, type II (top) and type I (bottom)."""
    names = list(dict.fromkeys(d.material))
    fig, axs = plt.subplots(2, len(names), figsize=(2.1 * len(names), 5.2), sharey=True, constrained_layout=True)
    for j, name in enumerate(names):
        for i, interaction in enumerate(("II_fsf", "I_fss")):
            ax = axs[i, j]
            for cond in ("g_s", "g_i", "g_sym"):
                q = d[(d.material == name) & (d.inter == interaction) & (d.cond == cond)].sort_values("ls")
                if len(q):
                    ax.plot(q.ls, q.P_6sig, "-o", ms=3, lw=1.5, color=COND_COLOUR[cond], label=COND_LABEL[cond])
            ax.set_ylim(0, 1); ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
            ax.set_title(f"{name} {'II' if interaction == 'II_fsf' else 'I'}", fontsize=9)
            if i == 1: ax.set_xlabel(r"$\lambda_s$ ($\mu$m)", fontsize=8)
            if j == 0: ax.set_ylabel("unfiltered purity, 6σ window", fontsize=8)
            ax.tick_params(labelsize=7)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Heralded purity along the off-plane GVM bands (max-$d_\\mathrm{eff}$ point per 1/10 of the band)", fontsize=10)
    return fig


if __name__ == "__main__":
    d = pd.read_csv(atlas_dir() / "purity_bands.csv")
    d["kind"] = d["kind"].fillna("")
    summary = summary_table(d)
    summary.to_csv(atlas_dir() / "purity_bands_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summary.round(3).to_string(index=False))
    purity_figure(d).savefig(atlas_dir() / "fig_purity_bands.png", dpi=160)
    print("fig written")
