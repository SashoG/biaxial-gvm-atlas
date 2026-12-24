"""Purity at the best off-plane C-band sources: for every data set, interaction, GVM condition and arm, the atlas
point with the largest |d_eff| that has that photon at 1.545 or 1.555 um and lies more than 2 deg from the planes.
Writes ``<results>/atlas/purity_cband.csv`` (input of purity_refine, robust_cband and cut_tolerance)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                              # before numpy is imported
from multiprocessing import Pool

import pandas as pd

from analyze_atlas import load_atlas
from purity_bands import purity_at_point, MIN_DPLANE_DEG
from settings import MAIN, CBAND_PICK, CONDITIONS, INTERACTIONS_SHOWN


def cband_sources():
    """Jobs (data set, interaction, atlas row) for purity_at_point."""
    jobs = []
    for name in MAIN:
        for interaction in INTERACTIONS_SHOWN:
            d = load_atlas(name, interaction)
            for cond in CONDITIONS:
                for arm in ("ls", "li"):
                    candidates = d[(d.cond == cond) & (d[arm] > CBAND_PICK[0]) & (d[arm] < CBAND_PICK[1])
                                   & (d.dplane > MIN_DPLANE_DEG)]
                    if len(candidates):
                        jobs.append((name, interaction, candidates.sort_values("deff", ascending=False).iloc[0]))
    return jobs


if __name__ == "__main__":
    jobs = cband_sources(); print(len(jobs), "points", flush=True)
    with Pool(worker_count()) as pool:
        rows = pool.map(purity_at_point, jobs)
    d = pd.DataFrame(rows)
    d.to_csv(atlas_dir() / "purity_cband.csv", index=False)
    (atlas_dir() / "purity_cband_pass1.csv").unlink(missing_ok=True)    # purity_refine starts from this table
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    columns = ["material", "inter", "cond", "lp", "ls", "li", "theta", "phi", "deff", "rho_max", "D_other", "L_mm",
               "fwhm_nm", "P_6sig", "P_T90", "P_inf", "kind"]
    print(d[columns].round(3).to_string(index=False))
