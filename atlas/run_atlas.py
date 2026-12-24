"""Atlas runner: every direction with collinear PM and one GVM condition, over a grid of (lambda_s, lambda_i).

Usage:
    python run_atlas.py [STEP_um [data set names ...]]     (defaults: step 0.02 um; all sets of the paper)
    python run_atlas.py 0.01                               (the published atlas, as run by run_all.py)

For each data set and interaction (type I f,s,s; type II f,s,f and f,f,s) the pairs (ls, li) of the cell-centred grid
are solved with ``t1cat.atlas.solve_pair``; pairs whose pump would be below the Sellmeier range are skipped.
Writes ``<results>/atlas/<set>__<interaction>.csv``, one row per solution (columns: see ``ATLAS_COLUMNS``).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/: settings
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")                    # one BLAS thread per worker (before numpy)
import csv
import time
from multiprocessing import Pool

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS, pump_wavelength
from t1cat.atlas import solve_pair
from t1cat.paths import atlas_csv, atlas_dir, worker_count
from settings import MAIN, ALT, wavelength_grid

ATLAS_COLUMNS = ["cond", "lp", "ls", "li", "theta", "phi", "plane", "D_ps", "D_pi", "deff", "deff_variant", "rho_max"]


def run_one(args):
    """Solve the whole grid for one data set and one interaction; returns a one-line log message."""
    name, interaction, step = args
    mat, modes = REGISTRY[name], INTERACTIONS[interaction]
    grid = wavelength_grid(name, step)
    t_start, n_solutions = time.time(), 0
    with open(atlas_csv(name, interaction), "w", newline="") as fh:
        writer = csv.DictWriter(fh, ATLAS_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for ls in grid:
            for li in grid:
                if interaction == "I_fss" and li < ls:    # signal and idler on the same mode: (ls, li) ~ (li, ls)
                    continue
                if pump_wavelength(ls, li) < mat.lmin:
                    continue
                for row in solve_pair(mat, ls, li, modes):
                    writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
                    n_solutions += 1
    return f"{name} {interaction}: {n_solutions} solutions, grid {len(grid)}^2, {time.time() - t_start:.0f} s"


if __name__ == "__main__":
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
    names = sys.argv[2:] or MAIN + ALT
    jobs = [(name, interaction, step) for name in names for interaction in INTERACTIONS]
    if not sys.argv[2:]:                      # full run: analyze_atlas recomputes the principal-plane curves
        (atlas_dir() / "plane_curves.csv").unlink(missing_ok=True)
    with Pool(worker_count()) as pool:
        for message in pool.imap_unordered(run_one, jobs):
            print(message, flush=True)
