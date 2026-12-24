"""Second pass of the pump-bandwidth optimisation: where the first pass gave P_6sig < 0.9 (asymmetric GVM) or
P_6sig < 0.8 (EPM), the bandwidth is searched again over the wider factors 0.1-1.4 of the scale rule, and the better
of the two results is kept (note "bandwidth re-optimised (0.1-1.4x)").

Applies to purity_bands.csv and purity_cband.csv. The first-pass tables are saved as <name>_pass1.csv on the first
run and the refined tables are always rebuilt from them, so running the script again gives the same result.
T1_REFINE_ONLY=KTA[,..] restricts the refinement of purity_bands.csv to those data sets.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
import os
import shutil

REFINE_FACTORS = "0.1,0.15,0.25,0.4,0.6,0.85,1.0,1.4"
os.environ["T1_FACTORS"] = REFINE_FACTORS   # must be set before purity_bands is imported (it reads it at import)
from multiprocessing import Pool

from t1cat.paths import single_thread_blas, atlas_dir, worker_count
single_thread_blas()                                             # before pandas (numpy) is imported
import pandas as pd

from purity_bands import purity_at_point

P6_THRESHOLD = {"asym": 0.9, "epm": 0.8}


def with_gvm_columns(r):
    """purity_at_point needs D_ps and D_pi: rebuild them from D_other (|D| of the broad arm) and the condition.

    Only |D_other| enters the purity, so the sign and the unused component are immaterial.
    """
    r = r.copy()
    if r.cond == "g_sym": r["D_ps"] = r.D_other; r["D_pi"] = -r.D_other
    elif r.cond == "g_s": r["D_pi"] = r.D_other; r["D_ps"] = 0.0
    else: r["D_ps"] = r.D_other; r["D_pi"] = 0.0
    return r


def main():
    for name in ("purity_bands", "purity_cband"):
        table, first_pass = atlas_dir() / f"{name}.csv", atlas_dir() / f"{name}_pass1.csv"
        if not os.path.exists(first_pass):
            shutil.copyfile(table, first_pass)
        d = pd.read_csv(first_pass)
        selected = (((d.kind == "asym") & (d.P_6sig < P6_THRESHOLD["asym"]))
                    | ((d.kind == "epm") & (d.P_6sig < P6_THRESHOLD["epm"])))
        only = os.environ.get("T1_REFINE_ONLY")          # e.g. "KTA": refine only these materials
        if only and name == "purity_bands":
            selected &= d.material.isin(only.split(","))
        idx = d.index[selected]
        jobs = [(r.material, r.inter, with_gvm_columns(r)) for _, r in d.loc[idx].iterrows()]
        print(name, len(jobs), "points to refine", flush=True)
        with Pool(worker_count()) as pool:
            refined = pool.map(purity_at_point, jobs)
        for k, row in zip(idx, refined):
            if row.get("P_6sig", 0) > d.at[k, "P_6sig"]:
                for column, value in row.items():
                    if column in d.columns: d.at[k, column] = value
                d.at[k, "note"] = "bandwidth re-optimised (0.1-1.4x)"
        d.to_csv(table, index=False)
        print(d.loc[idx, ["material", "inter", "cond", "ls", "li", "D_other", "fwhm_nm", "P_6sig", "P_T90"]].round(3)
              .to_string(index=False))


if __name__ == "__main__":
    main()
