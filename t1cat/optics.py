"""Linear optics of a biaxial crystal for an arbitrary propagation direction.

Frame: the dielectric (principal) frame x, y, z with n_x < n_y < n_z; a direction is given by the polar angle theta
(from z) and the azimuth phi (from x), both in degrees.

For a direction s the two eigenmodes are labelled 'f' (fast, smaller index) and 's' (slow, larger index).
Their indices come from the Fresnel equation of wave normals, which is a quadratic in u = 1/n^2 and is solved in
closed form; this is vectorised over wavelength and direction, so k(omega) and its derivatives are cheap.
The polarisation vectors (D, E), the Poynting walk-off and d_eff need the eigenvectors and are computed for a single
direction and wavelength at a time (the same method as the off-plane code offplane.py published in bibojsa v1.1.0,
Zenodo doi:10.5281/zenodo.23510815, folder manuscript/exploration_2026-09-21).

Units: wavelength in um, angular frequency omega in rad/s, k in 1/m, k' = dk/domega in s/m, k'' in s^2/m.
"""
import warnings

import numpy as np

#: speed of light in vacuum (m/s)
C = 299792458.0


def direction(theta_deg, phi_deg):
    """Unit propagation vector (3,) for polar angle theta and azimuth phi (deg)."""
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def omega_of(lam_um):
    """Angular frequency (rad/s) of vacuum wavelength ``lam_um`` (um)."""
    return 2 * np.pi * C / (np.asarray(lam_um, dtype=float) * 1e-6)


def lam_of(omega):
    """Vacuum wavelength (um) of angular frequency ``omega`` (rad/s)."""
    return 2 * np.pi * C / np.asarray(omega, dtype=float) * 1e6


def n_modes(mat, lam, s):
    """Indices (n_fast, n_slow) of the two eigenmodes along direction ``s``.

    Args:
        mat: a ``materials.Material``.
        lam: wavelength(s) in um (scalar or array).
        s:   unit direction vector(s), shape (3,) or (3, ...) for many directions at once.

    The Fresnel equation, written for u = 1/n^2 with the principal impermeabilities a = 1/n_x^2, b = 1/n_y^2,
    c = 1/n_z^2, reads u^2 - P u + Q = 0 with P = s_x^2 (b+c) + s_y^2 (a+c) + s_z^2 (a+b) and
    Q = s_x^2 b c + s_y^2 a c + s_z^2 a b. The larger root u belongs to the fast mode.
    """
    nx, ny, nz = mat.nxyz(lam)
    a, b, c = 1 / nx**2, 1 / ny**2, 1 / nz**2
    sx2, sy2, sz2 = np.asarray(s, dtype=float) ** 2
    p_coeff = sx2 * (b + c) + sy2 * (a + c) + sz2 * (a + b)
    q_coeff = sx2 * b * c + sy2 * a * c + sz2 * a * b
    # the discriminant is >= 0 analytically; clip rounding errors along the optical axes
    sqrt_disc = np.sqrt(np.maximum(p_coeff * p_coeff - 4 * q_coeff, 0.0))
    u_fast, u_slow = (p_coeff + sqrt_disc) / 2, (p_coeff - sqrt_disc) / 2
    return 1 / np.sqrt(u_fast), 1 / np.sqrt(u_slow)


def n_mode(mat, lam, s, mode):
    """Index of eigenmode ``mode`` ('f' or 's') along ``s``; vectorised like :func:`n_modes`."""
    n_fast, n_slow = n_modes(mat, lam, s)
    return n_fast if mode == "f" else n_slow


def k_mode(mat, omega, s, mode):
    """Wave number k = n omega / c (1/m) of eigenmode ``mode`` at angular frequency ``omega`` (rad/s)."""
    return n_mode(mat, lam_of(omega), s, mode) * omega / C


def kprime(mat, omega, s, mode, rel=1e-4):
    """Inverse group velocity k' = dk/domega (s/m), by 4th-order central differences with step ``rel * omega``."""
    omega = np.asarray(omega, dtype=float)
    h = rel * omega
    k = lambda w: k_mode(mat, w, s, mode)
    return (-k(omega + 2 * h) + 8 * k(omega + h) - 8 * k(omega - h) + k(omega - 2 * h)) / (12 * h)


def kdprime(mat, omega, s, mode, rel=1e-3):
    """Group-velocity dispersion k'' = d^2k/domega^2 (s^2/m), by 4th-order central differences."""
    omega = np.asarray(omega, dtype=float)
    h = rel * omega
    k = lambda w: k_mode(mat, w, s, mode)
    return (-k(omega + 2 * h) + 16 * k(omega + h) - 30 * k(omega) + 16 * k(omega - h) - k(omega - 2 * h)) / (12 * h**2)


def eigenmodes(mat, lam, s):
    """Eigenmodes along one direction at one wavelength.

    Returns ``{'f': mode, 's': mode}`` where each mode is a dict with
        n    refractive index,
        D    unit displacement vector,
        E    unit electric-field vector,
        S    unit Poynting vector,
        rho  walk-off angle between S and s (rad).

    D lies in the plane normal to s; with an orthonormal basis (u, v) of that plane the eigenproblem is the
    2x2 projection of the impermeability tensor diag(1/n_x^2, 1/n_y^2, 1/n_z^2), whose eigenvalues are 1/n^2.
    """
    nx, ny, nz = (float(v) for v in mat.nxyz(lam))
    impermeability = 1 / np.array([nx, ny, nz]) ** 2          # diagonal of the tensor
    s = np.asarray(s, dtype=float); s = s / np.linalg.norm(s)
    # any reference vector not parallel to s gives the transverse basis (u, v)
    reference = np.array([0.0, 0.0, 1.0]) if abs(s[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(s, reference); u /= np.linalg.norm(u)
    v = np.cross(s, u)
    projected = np.array([[u @ (impermeability * u), u @ (impermeability * v)],
                          [v @ (impermeability * u), v @ (impermeability * v)]])
    inv_n2, vectors = np.linalg.eigh(projected)               # ascending: [slow, fast]
    if abs(inv_n2[1] - inv_n2[0]) < 1e-9 * abs(inv_n2[0]):
        # along an optical axis the two modes are degenerate and eigh returns an arbitrary basis:
        # D, E, rho and d_eff are then undefined (Delta k is not smooth there either)
        warnings.warn(f"eigenmodes: direction {s} is within ~1e-9 of an optical axis at {lam} um; "
                      "polarizations are not defined", RuntimeWarning, stacklevel=2)
    modes = {}
    for mode, column in (("f", 1), ("s", 0)):
        D = vectors[0, column] * u + vectors[1, column] * v
        D /= np.linalg.norm(D)
        E = impermeability * D                                  # E is proportional to eta . D
        S = np.cross(E, np.cross(s, E)); S /= np.linalg.norm(S)  # S ~ E x H, H ~ s x E
        modes[mode] = dict(n=1 / np.sqrt(inv_n2[column]), D=D, E=E / np.linalg.norm(E), S=S,
                           rho=float(np.arccos(np.clip(S @ s, -1, 1))))
    return modes


def deff(mat, lp, ls, li, s, mp, ms, mi, use_E=False):
    """Effective nonlinear coefficient d_eff = e_p . d : e_s e_i (pm/V) of the interaction (mp, ms, mi) along ``s``.

    The unit vectors are the D vectors (the convention of the paper) or, with ``use_E=True``, the E vectors.
    The sign is kept; callers take |d_eff|. Returns NaN when the material has no verified d tensor.
    """
    if mat.d is None:
        return np.nan
    vector = "E" if use_E else "D"
    e_pump = eigenmodes(mat, lp, s)[mp][vector]
    e_signal = eigenmodes(mat, ls, s)[ms][vector]
    e_idler = eigenmodes(mat, li, s)[mi][vector]
    return float(np.einsum("i,ijk,j,k->", e_pump, mat.d, e_signal, e_idler))


def walkoffs(mat, lp, ls, li, s, mp, ms, mi):
    """Walk-off angles (rho_p, rho_s, rho_i) in rad of the three waves along ``s``."""
    return tuple(eigenmodes(mat, lam, s)[mode]["rho"] for lam, mode in ((lp, mp), (ls, ms), (li, mi)))
