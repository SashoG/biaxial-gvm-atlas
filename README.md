# t1cat: group-velocity matching in biaxial crystals in and beyond the principal planes

Code and data for A. Gaydardzhiev, "Group-velocity matching in biaxial crystals in and beyond the principal planes:
an atlas of spectrally pure photon-pair sources" (submitted to Optics & Laser Technology). Version 1.0.0, the first public release.

`t1cat` is the numerical model of the paper. It computes collinear phase matching (PM) and group-velocity matching (GVM) in biaxial crystals for an arbitrary
propagation direction (θ, φ), the effective nonlinearity from the displacement vectors, the walk-off, and the Schmidt
purity of the joint spectral amplitude; for two sources also the pair rate, heralding efficiency and purity with focused beams and
collection into single-mode fibre (`focused/`). The Python package is called `t1cat`; the repository is `biaxial-gvm-atlas`. It is self-contained and does not import `bibojsa` (the code of the related
BiBO paper, Opt. Express 34(26), 50621–50636 (2026), [doi:10.1364/OE.622047](https://doi.org/10.1364/OE.622047)), against which its BiBO results are checked.

Abbreviations: EPM, extended phase matching (symmetric GVM, k_p′ = (k_s′ + k_i′)/2); SHG, second-harmonic generation;
NCPM, noncritical phase matching; k′ = dk/dω, k″ = d²k/dω²; P_6σ and P_12σ, purity in a frequency window of ±6σ_p and
±12σ_p, where σ_p = Δω_p/(2√ln 2) and Δω_p is the intensity FWHM of the pump; P_∞, the extrapolation to an infinite window; P_T90, purity with a
filter that transmits 90 % of the pairs.

## Contents

| Path | Content |
|---|---|
| `t1cat/sellmeier.py` | Sellmeier forms, each with its stated validity range |
| `t1cat/materials.py` | crystals, Sellmeier sets and d tensors with sources; `REGISTRY`; the lists `PAPER_MAIN`, `PAPER_ALT`, `PAPER_ROBUSTNESS_ONLY`, `NOT_IN_PAPER` |
| `t1cat/optics.py` | eigen-indices for any direction (Fresnel equation in closed form), k′, k″, D and E vectors, walk-off, d_eff |
| `t1cat/gvm.py` | PM and GVM functions, in-plane GVM loci, symmetric GVM (EPM) |
| `t1cat/atlas.py` | 2D solver: all (θ, φ) that satisfy PM and one GVM condition for a pair (λs, λi); the fixed-cut solver and the small Newton solvers shared by the scripts |
| `t1cat/jsa.py` | joint spectral amplitude, purity P_6σ, P_12σ, P_∞ and filtered P_T90 |
| `t1cat/paths.py` | where the scripts read and write (`T1_RESULTS`, `T1_FIG_OUT`), worker count (`T1_NPROC`) |
| `atlas/` | scripts that produce the atlas and every table of the paper (see Pipeline); `atlas/settings.py` holds the settings they share (data sets, wavelength grid, telecom bands) |
| `paper_figs/make_figures.py` | Figs. 1–5 and S1 of the paper (written to `figures/`) |
| `paper_figs/band_maximum.py` | data of Fig. 3: the largest d_eff at each idler wavelength, found on the exact solution curve instead of the 10-nm grid |
| `paper_figs/purity_scaling.py` | data and one-parameter model of Fig. 4 (purity against the scaled dispersion β) |
| `focused/` | Gaussian-beam model of Sec. 7 and Sec. S8: `focus.py` (model), `sources.py` (the two sources), `run_scans.py` (scans of the waists), `optimize.py` (Tables 5 and S5, data of Fig. 6), `make_figure_curves.py` (Fig. 6), `benchmarks.py` (tests) |
| `checks/pump_chirp_check.py` | Sec. 4.3: origin of the offset between the purity and the β model (pump transform-limited at the entrance face or at the crystal centre) |
| `checks/cta_band_displacement.py` | Sec. 6: displacement of the CTA band between the Mikami and Fève Sellmeier sets |
| `benchmarks/` | validation (see Benchmarks) |
| `results/` | published outputs: `results/atlas/atlas_raw_csv.zip` (raw atlas, 14 data sets × 3 interactions), the tables derived from it, the scans and optima of the focused-beam model (`results/focused/`) and the benchmark printouts |

Crystals in the paper: KTP, RTP, KTA, RTA, CTA, LBO, BiBO, YCOB (8 main and 6 alternative Sellmeier sets, see
`PAPER_MAIN` and `PAPER_ALT`); the Cheng 1994 sets are used only for the robustness table. `KTA (Kato 1994)`
and `KTA (Feve 2000)` (a duplicate of the main KTA set) serve only the benchmarks (`NOT_IN_PAPER`).

In the atlas each Sellmeier set is used only inside the wavelength range given for it in `t1cat/materials.py` (the sources of
the LBO and YCOB main sets do not state a range explicitly). Outside the atlas, three calculations extrapolate on purpose:

- the robustness tables use the Cheng 1994 sets, measured to 1.5 µm, beyond that limit (`robust_edges.py`, `robust_cband.py`);
- the robustness table uses n_z of the alternative RTP set (Guillien 2003), fitted from 0.94 µm, at the shorter pump wavelengths;
- the YCOB benchmark against Jin et al. 2020 uses the Umemura 2001 set beyond 1.91 µm for two points, as in that paper
  (labelled "EXTRAPOLATED" in `check_table2.py`; also `bench06`).

## Installation

Download the archived release from Zenodo ([doi:10.5281/zenodo.25612556](https://doi.org/10.5281/zenodo.25612556)), or clone the repository:

    git clone https://github.com/SashoG/biaxial-gvm-atlas.git
    cd biaxial-gvm-atlas

Install the packages with one of the two commands:

    python -m pip install -r requirements.txt          # minimum versions
    python -m pip install -r requirements-lock.txt     # or the exact versions used for the paper

Unpack the raw atlas, from the top folder of the repository:

    python -m zipfile -e results/atlas/atlas_raw_csv.zip results/atlas

Without this step `bench11` checks only 11 of its 107 points, and `band_edges`, `band_maximum`, `analyze_atlas` and
`deff_E_vs_D` do not work; the last two also overwrite published tables with empty ones. A complete run of `run_all.py` computes the raw atlas itself.

Tested with Python 3.13, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2. The full sequence
`run_all.py` was run from an empty `results/` folder on Linux with these versions; the published results are its output. The scripts locate
their files relative to their own folder, so they can be started from any working directory. Every script that uses
worker processes has a `__main__` guard (needed for the spawn start method of Windows and macOS).

## Example

The off-plane CTA source of Table 3, a 1.607-µm signal and a 1.547-µm idler, run from the top folder:

```python
from t1cat.materials import REGISTRY
from t1cat.gvm import INTERACTIONS
from t1cat.atlas import solve_pair, direction_vectors
from t1cat.jsa import narrow_arm_pixel, purity_point

cta, modes = REGISTRY["CTA"], INTERACTIONS["II_fsf"]          # type II: fast pump, slow signal, fast idler
p = solve_pair(cta, 1.6071, 1.5471, modes, conds=["g_s"])[0]  # directions with phase matching and k_p' = k_s'
print(p["theta"], p["phi"], p["lp"], p["deff"], p["rho_max"])  # 80.89 deg, 21.26 deg, 0.7883 um, 3.19 pm/V, 11.2 mrad

s = direction_vectors(p["theta"], p["phi"]).ravel()
r = purity_point(cta, s, modes, p["lp"], p["ls"], p["li"], L_mm=10, fwhm_nm=10.1, pixel=narrow_arm_pixel(10, p["D_pi"]))
print(r["P_6sig"], r["P_T90"])                                # 0.949, 0.988
```

## Pipeline

    python run_all.py            # everything (a little over two hours on four cores)
    python run_all.py --list     # the steps, in order
    python run_all.py --from phi_scan
    python run_all.py --only make_figures

Order: `run_atlas` → `analyze_atlas` → `band_edges` → `phi_scan` → `cta_edges` → `purity_bands` → `purity_cband` →
`purity_refine` → `analyze_purity` → `robust_cband` (twice, the second with `T1_EXTRAP=1`) → `cband_uncertainty` →
`table5_cband` → `robust_edges` → `purity_vs_L` → `window_check` → `deff_E_vs_D` → `cut_tolerance` →
`band_maximum` → `make_figures` → `pump_chirp_check` → `cta_band_displacement` → focused-beam model: `run_scans` →
`optimize` (three times: tables, `figure`, `curves`) → `make_figure_curves`.

Mapping to the paper (S: Supplementary material):

| Paper | Scripts | Data in `results/` |
|---|---|---|
| Table 1 | `t1cat/materials.py` | |
| Tables 2, S1, S2 | `benchmarks/check_table2.py` | `check_table2.txt` |
| Table 3 | `phi_scan`, `cta_edges`, `table5_cband` | `atlas/table5_points.csv` |
| Tables 4, S4 | `robust_edges`, `robust_cband` | `atlas/robust_edges.csv`, `atlas/robust_cband*.csv` |
| Tables 5, S5 | `focused/optimize.py` | `focused/focus_optimum.csv` |
| Table S3 | `purity_vs_L` | `atlas/purity_vs_L.csv` |
| Figs. 1, 2, Sec. 4.1 | `run_atlas`, `analyze_atlas`, `band_edges`, `make_figures` | `atlas/atlas_raw_csv.zip`, `atlas/plane_curves.csv`, `atlas/band_edges*.csv` |
| Fig. 3 | `band_maximum`, `make_figures` | `atlas/band_maximum.csv` |
| Fig. 4, Sec. 4.3 | `purity_bands`, `purity_refine`, `purity_vs_L`, `purity_scaling`, `pump_chirp_check` | `atlas/purity_bands.csv`, `atlas/purity_scaling.csv`, `atlas/pump_chirp_check.csv` |
| Fig. 5 | `table5_cband`, `make_figures` | (computed when drawn) |
| Fig. 6, Secs. 7 and S8 | `focused/` | `focused/focus_optimum*.csv`, `focused/focus_scan_*.csv` |
| Fig. S1, Sec. S7 | `cut_tolerance`, `make_figures`, `benchmarks/bench10` | `atlas/cut_tolerance.csv`, `bench10_offplane_frame_rotation.csv` |
| Sec. 6, CTA band | `cta_band_displacement` | `atlas/cta_band_displacement.csv` |
| Sec. S2, E against D vectors | `deff_E_vs_D` | `atlas/deff_E_vs_D.csv` |
| Sec. S5, window law | `window_check` | `atlas/window_check.csv` |

The names `table5_cband.py`, `table5_points.csv` and `check_table2.py` keep an earlier numbering of the tables.
`focused/focus_front_*.csv` are the brightest scan points at or above each heralding efficiency, and
`focused/focus_design_points.csv` the ones from which `optimize.py` starts. The `*_log.csv` files list every run of the optimizer.

The raw atlas is distributed as `results/atlas/atlas_raw_csv.zip` and must be unpacked before single steps are run (see Installation);
only `make_figures.py` unpacks it by itself.

A new run reproduces the tables of the paper to the digits given there. The raw atlas may differ by one or two rows
in a few of the 42 files between platforms, because a point at the limit of a band may or may not converge.

**The scripts overwrite `results/`.** To keep the published data, set the environment variable `T1_RESULTS` to
another folder. `T1_NPROC` sets the number of worker processes (default 4); `T1_FIG_OUT` sets the output folder of the
figures (default `figures/`).

Every module and script starts with a docstring that says what it computes, what it reads and what it writes;
units follow one convention throughout (wavelengths in µm, angles in degrees, k′ in s/m, GVM printed in fs/mm; see
`t1cat/__init__.py`).

## Benchmarks

    python run_all_benchmarks.py         # PASS/FAIL benchmarks; non-zero exit code on failure
    python run_all_benchmarks.py --all   # also the informative ones and the tests of the focused-beam model
    python -m pytest benchmarks/check_table2.py
    python focused/benchmarks.py         # tests of the focused-beam model (Sec. S8)

| Benchmark | Type | What it checks |
|---|---|---|
| `bench01_bibo_offplane` | PASS/FAIL | off-plane continuation of the BiBO degenerate GVM point A of OE 2026 (reference: bibojsa v1.1.0, see below) |
| `check_table2` | PASS/FAIL | every row of Tables S1–S2: Kim 2021 (EPM, 5 isomorphs), Jin 2020 (LBO, YCOB), SHG angles incl. Mikami 2011 for CTA. 45 validation checks; 9 rows with a documented difference from the literature (incl. the SHG angles measured on other crystals) are printed as DOCUMENTED DIFFERENCE and only guard against changes of the code |
| `bench08_atlas_solver_vs_1d` | PASS/FAIL | 2D atlas solver against 1D root finding at φ = 30° and 60° (24 roots, 5 crystals) |
| `bench09_purity_vs_oe` | PASS/FAIL | purity of the OE points A–E to ≤ 1.2e-4 |
| `bench11_independent_offplane` | PASS/FAIL | the 11 sources of Table 3 and 96 random off-plane atlas points recomputed with separate code (projected-tensor eigenvalues, Richardson k′, `fsolve` at fixed direction): λ within 0.05 nm, d_eff and ρ within 0.5 % |
| `bench12_pm_angle_tables` | PASS/FAIL | phase-matching angles and noncritical wavelengths calculated in the Sellmeier papers with the same sets (Umemura 2007 BiBO, Kato & Takaoka 2002 KTP, Kato 2003 RTA incl. the Fève column, Umemura 2001 YCOB): 68 validation rows (angle within 0.06° or index mismatch ≤ 2e-5 inside the rounding window); 69 measured values as DOCUMENTED DIFFERENCE; 8 rows printed as UNRESOLVED with the reason (not counted) |
| `bench13_gvm_dispersion` | PASS/FAIL | Petrov 2010 Table 4 (Hobden NCPM wavelengths) and Table 5 (magic pump, θ, GVM) for BiBO: 12 validation rows; cross-checks with stated tolerances: KTP k′ along x (Laudenbach 2017), EPM along x (König & Wong 2004, measured 792.6 nm), Jin 2020 BiBO-xz GVM points |
| `bench14_deff` | PASS/FAIL | d_eff: Shoji 1997 KTP (3.4 pm/V), Pack 2005 Eqs. (13)–(14) for YCOB (projection and octant signs), order of the YCOB values measured by Aka (via Pack 2005) |
| `bench02`–`bench07`, `bench10` | informative | printouts behind Tables S1–S2, Sec. 6 and Sec. S7 (EPM, SHG, isomorphs, LBO, YCOB with the Segonds set, frame rotation) |

Reference data of the benchmarks (full citations in the docstring of each script):

- **OE 2026**: A. Gaydardzhiev, *Opt. Express* **34**(26), 50621–50636 (2026), [doi:10.1364/OE.622047](https://doi.org/10.1364/OE.622047). Its code and data are archived as
  bibojsa v1.1.0, Zenodo [doi:10.5281/zenodo.23510815](https://doi.org/10.5281/zenodo.23510815)
  (https://github.com/SashoG/bibojsa). `bench01` reads its reference values from
  `manuscript/exploration_2026-09-21/offplane_degenerate_loci.csv` (independent off-plane code) and `bench09` from
  `bibojsa/survey/window_tail.csv`. BiBO data in both: Petrov et al., *Laser Photon. Rev.* 4, 53 (2010), Table 2
  and Kleinman-averaged d. These are checks against a second implementation with the same input data, not against
  measurements.
- **Published values**: Kim, Lee, Lee, *Appl. Sci.* 11, 565 (2021); Jin et al., *Quantum Eng.* 2, e38 (2020);
  Kato, *IEEE JQE* 30, 881 (1994); Cheng et al., *APL* 63, 2618 (1993); Mikami et al., *J. Appl. Phys.* 109,
  023108 (2011); Lin et al., *Opt. Commun.* 80, 159 (1990); Shoji et al., *JOSA B* 14, 2268 (1997);
  Umemura et al., *Opt. Mater.* 30, 532 (2007); Kato & Takaoka, *Appl. Opt.* 41, 5040 (2002); Kato et al.,
  *Jpn. J. Appl. Phys.* 42, 6420 (2003); Umemura et al., *Jpn. J. Appl. Phys.* 40, 596 (2001); Liu et al.,
  *Opt. Express* 25, 11867 (2017); Petrov et al., *Laser Photon. Rev.* 4, 53 (2010), Tables 4–5; Laudenbach et al.,
  *Phys. Rev. Applied* 8, 024035 (2017); König & Wong, *APL* 84, 1644 (2004); Pack et al., *JOSA B* 22, 417 (2005).
- **Focused beams** (`focused/benchmarks.py`): Bennink, *Phys. Rev. A* 81, 053805 (2010).
- **Frame rotation** (`bench07`, `bench10`): Petrov et al. (2010); Traum et al., *Opt. Mater. Express* 4, 57 (2014).

## Citation and licence

Please cite the paper and, for the code and data, the Zenodo record of the release used (see `CITATION.cff`). Version 1.0.0,
used in the paper: [doi:10.5281/zenodo.25612556](https://doi.org/10.5281/zenodo.25612556). All versions:
[doi:10.5281/zenodo.25612555](https://doi.org/10.5281/zenodo.25612555). Code: MIT (`LICENSE`). Data in `results/`:
CC BY 4.0 (`LICENSE-DATA`).

The code was written with the assistance of an AI tool (Claude, Anthropic). The results were checked with the
benchmarks listed above.
