"""Focused pump and single-mode-fibre collection for a critically phase-matched bulk source (with walk-off).

Extends the collinear plane-wave joint spectrum of ``t1cat.jsa`` to Gaussian beams, in the formulation of
R. S. Bennink, Phys. Rev. A 81, 053805 (2010), with the Poynting walk-off of each wave added:

  * pump: Gaussian beam with waist w_p at the crystal centre; every beam may be elliptical, with separate waists
    along the two transverse axes e1, e2 of ``transverse_basis`` (simple astigmatic beam, both waists at z0);
  * collection: the two fibre modes imaged into the crystal are Gaussian beams with waists w_s and w_i at the centre;
  * each beam j propagates along the common wave-vector direction (collinear geometry) and its centre moves with the
    Poynting vector: c_j(z) = a_j + t_j z, t_j = transverse part of S_j / (S_j . s) (|t_j| = tan rho_j);
  * paraxial, with isotropic diffraction (k_j of the eigenmode); waists, k_j and t_j are taken at the centre
    wavelengths; the spectral dependence enters through the exact phase mismatch dk(ws, wi) of the fixed direction.

Quantities (z from -L/2 to L/2, all SI):

  overlap     O(z)   = int d2r  u_p u_s* u_i*                                (1/m)
  pair        Phi(dk) = int dz O(z) exp(i dk z)                              (dimensionless)
              -> joint spectral amplitude of the pairs collected in both fibres: alpha(ws+wi) Phi(dk(ws, wi))
  singles     D_c(dk) = sum over ALL transverse modes m of the uncollected partner of |Phi_m(dk)|^2
              (the collected photon in its fibre mode, the partner anywhere); computed in closed form in the transverse
              plane as a double integral over z, z'.

Rates (low gain; from the coupled-mode parametric gain and one vacuum photon per mode):

  pairs per pulse = K  int int dnu_s dnu_i  S_p(nu_s + nu_i) X(dk),   K = 2 w_s w_i d_eff^2 / (n_p n_s n_i eps0 c^3),

with S_p the energy spectral density of the pump pulse (J/Hz) and X = |Phi|^2 (pairs in both fibres) or D_c (singles).
Pairs per second and per mW of average pump power = (pairs per pulse) / (pulse energy) * 1e-3, for any repetition rate.
Heralding (Klyshko) efficiencies: eta_s = R_c / R_i-singles, eta_i = R_c / R_s-singles (no losses, unit detectors).
"""
from dataclasses import dataclass

import numpy as np

from t1cat.optics import eigenmodes, k_mode, omega_of, C
from t1cat.jsa import axes, fw_from_nm, sigma_of, schmidt_purity, narrow_arm_pixel

EPS0 = 8.8541878128e-12


def transverse_basis(s):
    """Orthonormal vectors (e1, e2) normal to the unit vector ``s``; e1 lies in the plane of s and the z axis when
    s is not along z (so in a principal plane containing z the walk-off is along e1 or e2 only)."""
    s = np.asarray(s, float) / np.linalg.norm(s)
    reference = np.array([0.0, 0.0, 1.0]) if abs(s[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(reference, s); e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, s)
    return e1, e2


@dataclass
class Wave:
    """One of the three waves at its centre wavelength: wave number k (1/m), index n, walk-off slope t (2,)."""
    lam: float
    n: float
    k: float
    t: np.ndarray
    rho: float


def waves_of(mat, s, modes, lp, ls, li, walkoff=True):
    """(pump, signal, idler) ``Wave`` objects of the interaction ``modes`` along ``s`` (wavelengths in um)."""
    e1, e2 = transverse_basis(s)
    out = []
    for lam, mode in zip((lp, ls, li), modes):
        m = eigenmodes(mat, lam, s)[mode]
        S = m["S"]
        t = np.array([S @ e1, S @ e2]) / (S @ np.asarray(s))
        out.append(Wave(lam, float(m["n"]), 2 * np.pi * m["n"] / (lam * 1e-6), t if walkoff else np.zeros(2),
                        m["rho"] if walkoff else 0.0))
    return out


@dataclass
class Beam:
    """Gaussian beam inside the crystal: waist radius w (1/e^2 intensity, m) at z0, centre offset a (2,) at z = 0.

    ``w`` is one number (round beam) or a pair (w1, w2) of waists along the transverse axes e1 and e2."""
    w: object
    z0: float = 0.0
    a: tuple = (0.0, 0.0)


def _A(beam, wave, z, axis):
    """Along one transverse axis: complex Gaussian coefficient A(z), u ~ exp(-A (x - c(z))^2), and the amplitude
    factor of the mode along that axis (the mode is the product of the two axes; unit power)."""
    w = beam.w if np.isscalar(beam.w) else beam.w[axis]
    q = 1 + 1j * (z - beam.z0) / (wave.k * w ** 2 / 2)
    return 1.0 / (w ** 2 * q), (2 / np.pi) ** 0.25 / np.sqrt(w * q)


def _centre(beam, wave, z, axis):
    return beam.a[axis] + wave.t[axis] * z


def nodes(L, n=400):
    """Gauss-Legendre nodes and weights on (-L/2, L/2)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return x * L / 2, w * L / 2


def overlap(z, waves, beams):
    """O(z) = int d2r u_p u_s* u_i* for the three Gaussian beams (pump, signal, idler)."""
    out = 1.0
    for axis in (0, 1):
        (Ap, Np), (As, Ns), (Ai, Ni) = (_A(b, w, z, axis) for b, w in zip(beams, waves))
        As, Ns, Ai, Ni = np.conj(As), np.conj(Ns), np.conj(Ai), np.conj(Ni)
        S = Ap + As + Ai
        cp, cs, ci = (_centre(b, w, z, axis) for b, w in zip(beams, waves))
        expo = -(Ap * cp ** 2 + As * cs ** 2 + Ai * ci ** 2) + (Ap * cp + As * cs + Ai * ci) ** 2 / S
        out = out * Np * Ns * Ni * np.sqrt(np.pi / S) * np.exp(expo)
    return out


def pair_amplitude(dk, L, waves, beams, n=400):
    """Phi(dk) = int O(z) exp(i dk z) dz for an array of phase mismatches ``dk`` (1/m)."""
    z, wz = nodes(L, n)
    return np.exp(1j * np.outer(dk, z)) @ (wz * overlap(z, waves, beams))


def singles_matrix(z, waves, beams, collected):
    """G(z, z'): sum over all transverse modes of the uncollected partner of c_m(z) c_m*(z').

    ``collected`` = 1 (signal in its fibre mode, idler free) or 2 (idler collected, signal free).
    """
    free = 3 - collected
    wave_p, wave_c, wave_f = waves[0], waves[collected], waves[free]
    beam_p, beam_c = beams[0], beams[collected]
    dz = z[:, None] - z[None, :]
    G = 1.0
    for axis in (0, 1):
        Ap, Np = _A(beam_p, wave_p, z, axis)
        Ac, Nc = (np.conj(v) for v in _A(beam_c, wave_c, z, axis))
        G = G * (Np * Nc)[:, None] * np.conj(Np * Nc)[None, :]
        xp, xc = _centre(beam_p, wave_p, z, axis), _centre(beam_c, wave_c, z, axis)
        a = Ap + Ac
        b = 2 * (Ap * xp + Ac * xc)
        c0 = -Ap * xp ** 2 - Ac * xc ** 2
        pref = np.sqrt(np.pi / a) * np.exp(c0 + b ** 2 / (4 * a))
        alpha = (1 / (4 * a))[:, None] + np.conj(1 / (4 * a))[None, :] - 1j * dz / (2 * wave_f.k)
        beta = (-1j * b / (2 * a))[:, None] + (1j * np.conj(b / (2 * a)))[None, :] + 1j * wave_f.t[axis] * dz
        G = G * pref[:, None] * np.conj(pref)[None, :] * np.sqrt(np.pi / alpha) * np.exp(beta ** 2 / (4 * alpha)) \
            / (2 * np.pi)
    return G


def singles_density(dk, L, waves, beams, collected, n=400):
    """D_c(dk) = int int dz dz' exp(i dk (z - z')) G(z, z') for an array ``dk`` (real, >= 0)."""
    z, wz = nodes(L, n)
    G = singles_matrix(z, waves, beams, collected) * wz[:, None] * wz[None, :]
    E = np.exp(1j * np.outer(dk, z))
    return np.einsum("kz,kz->k", E @ G, np.conj(E)).real


@dataclass
class Source:
    """A source of Table 3: material, direction, mode triple, centre wavelengths (um), d_eff (pm/V), length (m)."""
    mat: object
    s: np.ndarray
    modes: tuple
    lp: float
    ls: float
    li: float
    deff: float
    L: float = 10e-3


def spectral_grid(src, fwhm_nm, W=6.0, D_fs_per_mm=180.0, pixel=None):
    """Frequency axes (rad/s), pump envelope amplitude alpha, and dk (1/m) on the grid (rows: signal)."""
    wp0, ws0, wi0 = (float(omega_of(l)) for l in (src.lp, src.ls, src.li))
    fw = fw_from_nm(fwhm_nm, src.lp)
    sigma = sigma_of(fw)
    pixel = pixel or narrow_arm_pixel(src.L * 1e3, D_fs_per_mm)
    ws, wi, clipped = axes(src.mat, ws0, wi0, W * sigma, pixel)
    Ws, Wi = np.meshgrid(ws, wi, indexing="ij")
    kp = k_mode(src.mat, (Ws + Wi).ravel(), src.s, src.modes[0]).reshape(Ws.shape)
    dk = kp - k_mode(src.mat, ws, src.s, src.modes[1])[:, None] - k_mode(src.mat, wi, src.s, src.modes[2])[None, :]
    alpha = np.exp(-(Ws + Wi - wp0) ** 2 / (2 * sigma ** 2))
    return dict(ws=ws, wi=wi, dk=dk, alpha=alpha, sigma=sigma, clipped=clipped)


def _on_grid(dk_grid, func, n_table=3001):
    """Evaluate a function of dk on a table and interpolate it linearly on the 2D dk grid."""
    table = np.linspace(dk_grid.min(), dk_grid.max(), n_table)
    values = func(table)
    if np.iscomplexobj(values):
        return np.interp(dk_grid, table, values.real) + 1j * np.interp(dk_grid, table, values.imag)
    return np.interp(dk_grid, table, values)


def fwhm_nm(profile, omega):
    """FWHM in nm (at the peak wavelength) of a sampled spectrum on an angular-frequency axis."""
    p = profile / profile.max()
    above = np.nonzero(p >= 0.5)[0]
    lo, hi = above[0], above[-1]
    def cross(j_out, j_in):
        return omega[j_out] + (0.5 - p[j_out]) * (omega[j_in] - omega[j_out]) / (p[j_in] - p[j_out])
    left = cross(lo - 1, lo) if lo > 0 else omega[0]
    right = cross(hi + 1, hi) if hi < len(p) - 1 else omega[-1]
    lam = 2 * np.pi * C / omega[int(np.argmax(p))]
    return abs(right - left) * lam ** 2 / (2 * np.pi * C) * 1e9


def evaluate(src, waves, beams, grid, nz=400, singles=True, n_table=3001, pump_tl_at="entrance"):
    """Rates, heralding efficiencies and purity of the fibre-coupled source for one set of beams.

    ``pump_tl_at``: plane in which the pump pulse is transform-limited, "entrance" (z = -L/2, the convention of
    ``t1cat.jsa``, whose amplitude carries exp(i dk L/2)) or "centre" (z = 0). It changes only the purity.

    Returns a dict: R_c (collected pairs per s and mW), R_s, R_i (singles in the signal / idler fibre per s and mW),
    eta_s = R_c / R_i (signal collected given a herald in the idler fibre), eta_i = R_c / R_s, purity (Schmidt, same
    window as the plane-wave value P_6sig of the paper), FWHM of the collected signal and idler (nm), and the centre
    shift of the idler (nm).
    """
    L = src.L
    phi = _on_grid(grid["dk"], lambda dk: pair_amplitude(dk, L, waves, beams, nz), n_table)
    f = grid["alpha"] * phi * (np.exp(1j * grid["dk"] * L / 2) if pump_tl_at == "entrance" else 1.0)
    wp0, ws0, wi0 = (float(omega_of(l)) for l in (src.lp, src.ls, src.li))
    K = 2 * ws0 * wi0 * (src.deff * 1e-12) ** 2 / (waves[0].n * waves[1].n * waves[2].n * EPS0 * C ** 3)
    # S_p(nu)/E_p = alpha^2 / int alpha^2 dnu ; dnu_s dnu_i = dws dwi / (2 pi)^2
    dws, dwi = grid["ws"][1] - grid["ws"][0], grid["wi"][1] - grid["wi"][0]
    norm = np.sqrt(np.pi) * grid["sigma"] / (2 * np.pi)                  # int alpha^2 dnu
    weight = grid["alpha"] ** 2 / norm * dws * dwi / (2 * np.pi) ** 2
    per_mW = K * 1e-3
    out = dict(R_c=per_mW * float(np.sum(weight * np.abs(phi) ** 2)), purity=schmidt_purity(f))
    intensity = np.abs(f) ** 2
    out["fwhm_s_nm"] = fwhm_nm(intensity.sum(axis=1), grid["ws"])
    out["fwhm_i_nm"] = fwhm_nm(intensity.sum(axis=0), grid["wi"])
    wi_mean = float(np.sum(intensity.sum(axis=0) * grid["wi"]) / intensity.sum())
    out["idler_shift_nm"] = (2 * np.pi * C / wi_mean - 2 * np.pi * C / wi0) * 1e9
    if singles:
        for name, collected in (("R_s", 1), ("R_i", 2)):
            dens = _on_grid(grid["dk"], lambda dk: singles_density(dk, L, waves, beams, collected, nz), n_table)
            out[name] = per_mW * float(np.sum(weight * dens))
        out["eta_s"] = out["R_c"] / out["R_i"]
        out["eta_i"] = out["R_c"] / out["R_s"]
    return out
