"""t1cat: collinear phase matching, group-velocity matching (GVM) and spectral purity in biaxial crystals,
for any propagation direction (theta, phi) - the code of the paper
"Group-velocity matching in biaxial crystals in and beyond the principal planes: an atlas of spectrally pure
photon-pair sources".

Modules, from the bottom up:
    sellmeier   dispersion formulas n^2(lambda), each with its stated range of validity
    materials   crystals: Sellmeier sets, d tensors and their sources; REGISTRY and the data-set lists of the paper
    optics      indices of the two eigenmodes for any direction, k', k'', D/E vectors, walk-off, d_eff
    gvm         phase mismatch and GVM along a fixed direction; 1D solvers along a path (benchmarks)
    atlas       2D solver: every direction with PM and one GVM condition for a pair (lambda_s, lambda_i)
    jsa         joint spectral amplitude and heralded (Schmidt) purity
    paths       file locations and run-time settings shared by the scripts

Conventions: wavelengths in um; angles in degrees (theta from z, phi from x, dielectric frame n_x < n_y < n_z);
angular frequencies in rad/s; k in 1/m, k' = dk/domega in s/m (GVM printed in fs/mm); the two eigenmodes of a
direction are 'f' (fast, smaller index) and 's' (slow); an interaction is a mode triple (pump, signal, idler).

Self-contained: does NOT import or modify bibojsa (v1.1.0, Zenodo doi:10.5281/zenodo.23510815), the code of
A. Gaydardzhiev, Opt. Express 34(26), 50621-50636 (2026), doi:10.1364/OE.622047, against which it is
validated (bench01, bench09).
The general-direction optics (eigenvectors, walk-off, d_eff contraction) and the degenerate loci in (theta, phi)
follow the independent off-plane code published with that archive (manuscript/exploration_2026-09-21/offplane.py).
"""

__version__ = "1.0.0"
