"""Regenerate every table and figure of the paper from scratch, in the order the scripts depend on each other.

Usage:
    python run_all.py                 # full pipeline (a little over two hours on four cores)
    python run_all.py --from phi_scan # resume from a step
    python run_all.py --only make_figures
    python run_all.py --list

Outputs go to results/ (or to the folder given by the environment variable T1_RESULTS); figures go to figures/
(or T1_FIG_OUT). Running the pipeline OVERWRITES the published results
in results/ unless T1_RESULTS points elsewhere. T1_NPROC sets the number of worker processes.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent

# (step name, script relative to this folder, arguments, extra environment)
STEPS = [
    ("run_atlas", "atlas/run_atlas.py", ["0.01"], {}),           # 14 data sets x 3 interactions, 10-nm grid
    ("analyze_atlas", "atlas/analyze_atlas.py", [], {}),         # coverage metrics, plane curves (Fig. 2, Sec. 4.1)
    ("band_edges", "atlas/band_edges.py", [], {}),               # band edges vs principal-plane curves (Sec. 4.1)
    ("phi_scan", "atlas/phi_scan.py", [], {}),                   # bands at a fixed C-band photon (Table 3, Sec. 5)
    ("cta_edges", "atlas/cta_edges.py", [], {}),                 # CTA edges and the Fig. 5 point (Sec. 5)
    ("purity_bands", "atlas/purity_bands.py", [], {}),           # purity along the bands (Fig. 4)
    ("purity_cband", "atlas/purity_cband.py", [], {}),           # best off-plane C-band points
    ("purity_refine", "atlas/purity_refine.py", [], {}),         # refine the pump bandwidth where P < 0.9
    ("analyze_purity", "atlas/analyze_purity.py", [], {}),       # purity summary
    ("robust_cband", "atlas/robust_cband.py", [], {}),           # Table S4, BiBO and YCOB rows
    ("robust_cband_cheng", "atlas/robust_cband.py", [], {"T1_EXTRAP": "1"}),  # same, Cheng 1994 (extrapolated)
    ("cband_uncertainty", "atlas/cband_uncertainty.py", [], {}),  # band displacement between Sellmeier sets (Sec. 6)
    ("table5_cband", "atlas/table5_cband.py", [], {}),           # Table 3 (exact in-plane edges, both FWHM)
    ("robust_edges", "atlas/robust_edges.py", [], {}),           # Tables 4 and S4, KTP-isomorph rows
    ("purity_vs_L", "atlas/purity_vs_L.py", [], {}),             # Table S3
    ("window_check", "atlas/window_check.py", [], {}),           # Sec. S5, test of P(W) = P_inf + C/W
    ("deff_E_vs_D", "atlas/deff_E_vs_D.py", [], {}),             # Sec. S2, d_eff with E against D vectors
    ("cut_tolerance", "atlas/cut_tolerance.py", [], {}),         # Fig. S1
    ("band_maximum", "paper_figs/band_maximum.py", [], {}),      # Fig. 3, largest d_eff on the exact curves (about 10 min)
    ("make_figures", "paper_figs/make_figures.py", [], {}),      # Figs. 1-5 and S1
    ("pump_chirp", "checks/pump_chirp_check.py", [], {}),        # Sec. 4.3, origin of the offset from the beta model
    ("cta_displacement", "checks/cta_band_displacement.py", [], {}),  # Sec. 6, CTA band edges in two Sellmeier sets
    ("focus_scans", "focused/run_scans.py", [], {}),             # Sec. 7, S8: scans of the round waists (starting points)
    ("focus_optimum", "focused/optimize.py", [], {}),            # Tables 5 and S5
    ("focus_optimum_curve", "focused/optimize.py", ["figure"], {}),   # Fig. 6, elliptical-beam curve
    ("focus_optimum_curves", "focused/optimize.py", ["curves"], {}),  # Fig. 6, remaining thresholds
    ("focus_figure", "focused/make_figure_curves.py", [], {}),   # Fig. 6
]


def parse_args(argv):
    names = [step[0] for step in STEPS]
    parser = argparse.ArgumentParser(description="Regenerate every table and figure of the paper.")
    parser.add_argument("--list", action="store_true", help="print the steps in order and exit")
    parser.add_argument("--from", dest="start", choices=names, metavar="STEP", help="resume from this step")
    parser.add_argument("--only", choices=names, metavar="STEP", help="run this step only")
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.list:
        print("\n".join(step[0] for step in STEPS))
        return 0
    steps = STEPS
    if args.start:
        steps = STEPS[[step[0] for step in STEPS].index(args.start):]
    if args.only:
        steps = [step for step in STEPS if step[0] == args.only]
    for name, script, script_args, extra_env in steps:
        print(f"=== {name}: {script} {' '.join(script_args)}", flush=True)
        result = subprocess.run([sys.executable, str(CODE / script), *script_args], cwd=CODE,
                                env={**os.environ, **extra_env})
        if result.returncode:
            print(f"step {name} failed (exit {result.returncode})")
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
