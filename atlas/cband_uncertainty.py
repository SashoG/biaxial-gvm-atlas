"""Partners of a C-band photon (off-plane band) for the main and the alternative Sellmeier sets of each crystal
(Sec. 6): one table per crystal on stdout, no file. Reads the raw atlas files."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # code/: the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # code/atlas/
import pandas as pd

from analyze_atlas import load_atlas, partner_ranges
from settings import ALT_OF, CBAND_PICK, CONDITIONS, INTERACTIONS_SHOWN

if __name__ == "__main__":
    rows = []
    for family, alts in ALT_OF.items():
        for name in [family] + alts:
            for interaction in INTERACTIONS_SHOWN:
                d = load_atlas(name, interaction)
                for cond in CONDITIONS:
                    solutions = d[d.cond == cond]
                    for arm, other in (("ls", "li"), ("li", "ls")):
                        selected = solutions[(solutions[arm] > CBAND_PICK[0]) & (solutions[arm] < CBAND_PICK[1])]
                        rows.append(dict(family=family, set=name, inter=interaction, cond=cond, cband_arm=arm,
                                         partner=partner_ranges(selected[other])))
    d = pd.DataFrame(rows)
    wide = d.pivot_table(index=["family", "inter", "cond", "cband_arm"], columns="set", values="partner", aggfunc="first")
    wide = wide[(wide.fillna("") != "").any(axis=1)]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 30)
    for family, g in wide.groupby(level=0):
        print(g.dropna(axis=1, how="all").fillna("-").to_string()); print()
