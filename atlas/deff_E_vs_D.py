"""Sec. S2: d_eff with unit E vectors against unit D vectors (the convention of the paper) along the
type-II k_p'=k_s' bands. For each crystal 150 atlas points are sampled (fixed seed); at each point the sign variant
with the largest |d_eff| (D vectors) is used, and E/D - 1 is reported in per cent (points with |d_eff| <= 0.05 pm/V
are skipped). Writes ``<results>/atlas/deff_E_vs_D.csv``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
import numpy as np
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import sign_variants
from t1cat.optics import deff
from t1cat.paths import atlas_dir
from analyze_atlas import load_atlas
from settings import MAIN

SAMPLES_PER_CRYSTAL = 150
SEED = 1
MIN_DEFF = 0.05            # pm/V

if __name__ == "__main__":
    modes = INTERACTIONS["II_fsf"]
    rows = []
    for name in MAIN:
        try:
            d = load_atlas(name, "II_fsf")
        except FileNotFoundError:
            continue
        d = d[d.cond == "g_s"]
        d = d.sample(min(SAMPLES_PER_CRYSTAL, len(d)), random_state=SEED)
        relative = []
        for _, r in d.iterrows():
            variants = sign_variants(r.theta, r.phi)
            deff_D = [deff(REGISTRY[name], r.lp, r.ls, r.li, s, *modes) for s in variants]
            best = int(np.argmax(np.abs(deff_D)))
            deff_E = deff(REGISTRY[name], r.lp, r.ls, r.li, variants[best], *modes, use_E=True)
            if abs(deff_D[best]) > MIN_DEFF:
                relative.append(abs(deff_E) / abs(deff_D[best]) - 1)
        relative = np.array(relative) * 100
        rows.append(dict(material=name, n=len(relative), min_pct=relative.min(), median_pct=np.median(relative),
                         max_pct=relative.max()))
    o = pd.DataFrame(rows)
    o.to_csv(atlas_dir() / "deff_E_vs_D.csv", index=False)
    print(o.round(2).to_string(index=False))
