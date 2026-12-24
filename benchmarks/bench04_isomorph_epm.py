"""bench04: degenerate type-II EPM (g_sym=0) for all KTP isomorphs vs Kim, Lee, Lee, Appl. Sci. 11, 565 (2021),
doi:10.3390/app11020565, Tables 2-3 (reference values in KIM below).

Sellmeier sets used by Kim 2021:
  * KTP: Kato & Takaoka, Appl. Opt. 41, 5040 (2002);
  * RTP: Guillien et al., Opt. Mater. 22, 155 (2003);
  * RTA: Kato, Takaoka, Umemura, Jpn. J. Appl. Phys. 42, 6420 (2003);
  * KTA and CTA: Feve et al., J. Opt. Soc. Am. B 17, 775 (2000).

Informative printout. The like-for-like rows (registry names "KTP", "RTP (Guillien 2003)", "RTA", "KTA" = Feve 2000,
"CTA (Feve 2000)") are checked with tolerances in check_table2.py. The other rows use other Sellmeier sets and are
expected to differ from Kim:
  * "RTP": Mikami et al., Opt. Mater. 31, 1628 (2009);
  * "CTA": Mikami et al., J. Appl. Phys. 109, 023108 (2011);
  * "RTA (Feve 2000)";
  * "KTA (Kato 1994)": IEEE J. Quantum Electron. 30, 881 (1994).
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t1cat.paths import results_dir
from t1cat.materials import REGISTRY
from t1cat.gvm import degenerate_sym_gvm, INTERACTIONS
from t1cat.optics import direction, walkoffs, deff

KIM = {  # phi=0 row of Table 3 and ranges of Table 2: (lp_phi0 nm, theta_phi0, deff, theta range, lp range)
    "KTP": (952.19, 49.2, 2.80, "40.3-49.2", "941.9-952.2"),
    "RTP": (964.98, 52.8, 3.17, "42.7-52.8", "950.3-965.0"),
    "RTA": (1035.27, 53.9, 3.17, "45.1-53.9", "1023.4-1035.3"),
    "KTA": (1051.4, 48.1, 2.71, "42.3-48.1", "1032.0-1051.4"),
    "KTA (Kato 1994)": (1051.4, 48.1, 2.71, "42.3-48.1", "1032.0-1051.4"),
    "CTA": (1034.0, 69.4, 3.18, "47.3-69.4", "1026.1-1034.0"),
    "RTP (Guillien 2003)": (964.98, 52.8, 3.17, "42.7-52.8", "950.3-965.0"),
    "KTA (Feve 2000)": (1051.4, 48.1, 2.71, "42.3-48.1", "1032.0-1051.4"),
    "RTA (Feve 2000)": (1035.27, 53.9, 3.17, "45.1-53.9", "1023.4-1035.3"),
    "CTA (Feve 2000)": (1034.0, 69.4, 3.18, "47.3-69.4", "1026.1-1034.0"),
}
out = []
for name, ref in KIM.items():
    mat = REGISTRY[name]
    res = {}
    for phi in (0, 45, 90):
        rows = degenerate_sym_gvm(mat, INTERACTIONS["II_fsf"], phi, theta_grid=np.arange(0.5, 90.0, 0.5))
        res[phi] = rows
    line = [f"== {name}: Kim phi=0: lp={ref[0]} nm theta={ref[1]} deff={ref[2]}; Kim ranges theta {ref[3]}, lp {ref[4]}"]
    for phi, rows in res.items():
        for r in rows:
            s = direction(r["theta"], phi); lp = r["lp"]
            d = abs(deff(mat, lp, 2 * lp, 2 * lp, s, "f", "s", "f"))
            rho = max(walkoffs(mat, lp, 2 * lp, 2 * lp, s, "f", "s", "f")) * 180 / np.pi
            line.append(f"   ours phi={phi:2d}: theta={r['theta']:6.2f} lp={1e3*lp:8.2f} nm deff={d:5.2f} pm/V rho_max={rho:4.2f} deg")
        if not rows:
            line.append(f"   ours phi={phi:2d}: none")
    print("\n".join(line)); out += line
results_dir().mkdir(parents=True, exist_ok=True)
(results_dir() / "bench04_isomorph_epm.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
