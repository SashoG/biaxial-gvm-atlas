"""Run the benchmarks of t1cat.

PASS/FAIL (explicit tolerances; the exit code is non-zero if any fails):
    bench01_bibo_offplane     BiBO off-plane continuation of the OE degenerate point
    check_table2              every row of Tables S1-S2 of the paper (Kim 2021, Jin 2020, SHG, Mikami 2011)
    bench08_atlas_solver_vs_1d  2D atlas solver vs 1D root finding at fixed azimuth (24 roots)
    bench09_purity_vs_oe      purity of the OE points A-E (P_6sigma, P_12sigma, P_T90)
    bench11_independent_offplane  off-plane nondegenerate points (Table 3 and atlas) recomputed with separate code
    bench12_pm_angle_tables   PM angles / noncritical wavelengths of the Sellmeier papers (BiBO, KTP, RTA, YCOB)
    bench13_gvm_dispersion    k', k'' and GVM points (Petrov 2010 Tables 4-5, Laudenbach 2017, Koenig 2004, Jin 2020)
    bench14_deff              d_eff (Shoji 1997 KTP, Pack 2005 closed forms, YCOB octants)

Informative (print tables used in the reports; no pass/fail):
    focused/benchmarks.py     tests of the focused-beam model (Sec. S8), printed only
    bench02, bench03, bench04, bench05, bench06, bench07, bench10

Usage: python run_all_benchmarks.py [--all]   (--all also runs the informative ones)
"""
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent / "benchmarks"
CHECKED = ["bench01_bibo_offplane", "check_table2", "bench08_atlas_solver_vs_1d", "bench09_purity_vs_oe",
           "bench11_independent_offplane", "bench12_pm_angle_tables", "bench13_gvm_dispersion", "bench14_deff"]
INFORMATIVE = ["bench02_ktp_rtp_epm", "bench03_shg_sanity", "bench04_isomorph_epm", "bench05_lbo_jin2020",
               "bench06_ycob_jin2020", "bench07_oe_frame_rotation", "bench10_offplane_frame_rotation",
               "focused/benchmarks"]


def run(name):
    """Run one benchmark script from the top folder and return its exit code (0 = PASS)."""
    print(f"=== {name}", flush=True)
    return subprocess.run([sys.executable, str((BENCH_DIR if name != "focused/benchmarks" else BENCH_DIR.parent) / f"{name}.py")], cwd=BENCH_DIR.parent).returncode


if __name__ == "__main__":
    status = {name: run(name) for name in CHECKED}
    if "--all" in sys.argv:
        for name in INFORMATIVE:
            run(name)
    print("\nSUMMARY")
    for name, returncode in status.items():
        print(f"  {name:32s} {'PASS' if returncode == 0 else 'FAIL'}")
    sys.exit(0 if all(returncode == 0 for returncode in status.values()) else 1)
