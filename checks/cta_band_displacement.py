"""Sec. 6: displacement of the type-II k_p'=k_s' band of CTA between the
Mikami (main) and Feve 2000 Sellmeier sets.

The band at a fixed signal (or idler) wavelength runs between two principal-plane edges. Both edges are solved exactly
in the plane with ``solve_in_plane`` of atlas/table5_cband.py (the function behind Table 3), for both sets, and
the partner wavelengths are compared.

Usage:  python cta_band_displacement.py [fixed wavelength in um, default 1.5471]
Writes ``<results>/atlas/cta_band_displacement.csv``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the t1cat package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas"))   # table5_cband
import pandas as pd

from t1cat.materials import REGISTRY
from t1cat.paths import atlas_dir
from table5_cband import solve_in_plane


def main(fixed_um=1.5471):
    sets = {"Mikami": REGISTRY["CTA"], "Feve": REGISTRY["CTA (Feve 2000)"]}
    # (set, fixed arm): [(plane, start angle along the plane in deg, start partner in um)], from the off-plane atlas
    starts = {("Mikami", "ls"): [("yz", 59.0, 1.552), ("xz", 75.5, 1.682)],
              ("Feve", "ls"): [("yz", 52.5, 1.642), ("xz", 72.2, 1.777)],
              ("Mikami", "li"): [("yz", 59.3, 1.5498), ("xy", 8.0, 1.614)],
              ("Feve", "li"): [("yz", 56.0, 1.584), ("xy", 10.0, 1.631)]}
    rows = []
    for (name, arm), edges in starts.items():
        for plane, angle0, partner0 in edges:
            angle, partner = solve_in_plane(sets[name], arm, fixed_um, plane, angle0, partner0)
            rows.append(dict(set=name, fixed=arm, edge=plane, angle_deg=angle, partner_um=partner))
    r = pd.DataFrame(rows)
    r.to_csv(atlas_dir() / "cta_band_displacement.csv", index=False)
    print(r.round(4).to_string(index=False))
    w = r.pivot_table(index=["fixed", "edge"], columns="set", values="partner_um")
    w["shift_nm"] = (w.Feve - w.Mikami) * 1e3
    print(w.round(4).to_string())


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.5471)
