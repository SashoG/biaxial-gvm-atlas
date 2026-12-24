"""Joint spectral amplitude (JSA) and heralded purity for any propagation direction.

Same model and conventions as A. Gaydardzhiev, Opt. Express 34(26), 50621-50636 (2026), doi:10.1364/OE.622047 (bibojsa
v1.1.0, Zenodo doi:10.5281/zenodo.23510815: bibojsa/jsa.py and examples/window_tail.py), re-implemented on top of
``t1cat.optics`` so that it also works off the principal planes (bibojsa is not imported):

  f(ws, wi) = alpha(ws + wi) * sinc(dk L/2) * exp(i dk L/2),   alpha = exp(-(ws + wi - wp0)^2 / (2 sigma^2)),

  * dk = k_p(ws + wi) - k_s(ws) - k_i(wi) exactly from the Sellmeier set, at the FIXED direction s (the crystal cut
    does not change across the spectrum);
  * sigma is the rms width of the pump amplitude, set from the FWHM of the pump INTENSITY spectrum;
  * the JSA is sampled in a square window of half-width W*sigma about (ws0, wi0);
  * purity P = sum(lambda_k^2) with the Schmidt weights lambda_k from the singular values of f;
  * the window dependence P(W) = P_inf + C/W is used to extrapolate to an infinite window (P_inf);
  * filtered purity P_T: a Gaussian amplitude filter on the narrow (heralding) arm, with its width chosen so that
    a fraction T of the pairs is transmitted.

Frequencies are angular frequencies in rad/s; FWHM values in nm refer to the pump wavelength.
"""
import numpy as np
from scipy.optimize import brentq

from .optics import k_mode, C

LN2 = np.log(2.0)


def fw_from_nm(fwhm_nm, lam_um):
    """Convert a spectral FWHM from wavelength (nm, at ``lam_um``) to angular frequency (rad/s)."""
    return 2 * np.pi * C / (lam_um * 1e-6) ** 2 * fwhm_nm * 1e-9


def nm_from_fw(fw, lam_um):
    """Inverse of :func:`fw_from_nm`: FWHM in angular frequency (rad/s) -> FWHM in nm at ``lam_um``."""
    return fw / (2 * np.pi * C / (lam_um * 1e-6) ** 2) * 1e9


def sigma_of(fw):
    """rms width of a Gaussian AMPLITUDE whose INTENSITY has the FWHM ``fw`` (same units)."""
    return fw / (2.0 * np.sqrt(LN2))


def narrow_arm_pixel(L_mm, D_fs_per_mm):
    """Frequency step (rad/s) of the JSA grid for a source with GVM ``D`` = |k_p' - k'| of the broad arm.

    The narrow arm has a phase-matching width of about 2*pi/(L |D|); twelve pixels across it resolve the sinc,
    and the step is capped at 1 rad/ps.
    """
    return min(1.0e12, 2 * np.pi / (L_mm * D_fs_per_mm * 1e-15) / 12)


def axes(mat, ws0, wi0, half, pixel):
    """Signal and idler frequency axes of a square JSA window.

    Returns ``(ws, wi, clipped)``: two arrays of the same length covering ``w0 +- half`` with step ~``pixel``,
    each cut to the validity range of the Sellmeier set; ``clipped`` is True if the cut was needed (the window is
    then smaller than requested and the purity of that window is not used for the extrapolation).
    """
    w_min, w_max = 2 * np.pi * C / (mat.lmax * 1e-6), 2 * np.pi * C / (mat.lmin * 1e-6)
    n_points = int(2 * half / pixel) + 1
    ws = np.linspace(max(ws0 - half, w_min), min(ws0 + half, w_max), n_points)
    wi = np.linspace(max(wi0 - half, w_min), min(wi0 + half, w_max), n_points)
    clipped = ws0 - half < w_min or ws0 + half > w_max or wi0 - half < w_min or wi0 + half > w_max
    return ws, wi, clipped


def jsa(mat, s, modes, wp0, ws, wi, L_m, fw):
    """Complex JSA on the grid ``ws`` x ``wi`` (rows: signal, columns: idler).

    Args:
        mat, s, modes: material, unit direction (3,), mode triple (pump, signal, idler).
        wp0: centre frequency of the pump (rad/s).
        L_m: crystal length in METRES.
        fw:  pump intensity FWHM (rad/s).
    """
    mode_p, mode_s, mode_i = modes
    Ws, Wi = np.meshgrid(ws, wi, indexing="ij")
    k_signal = k_mode(mat, ws, s, mode_s)[:, None]
    k_idler = k_mode(mat, wi, s, mode_i)[None, :]
    k_pump = k_mode(mat, (Ws + Wi).ravel(), s, mode_p).reshape(Ws.shape)
    half_phase = (k_pump - k_signal - k_idler) * L_m / 2.0      # dk L / 2
    pump_envelope = np.exp(-(Ws + Wi - wp0) ** 2 / (2 * sigma_of(fw) ** 2))
    return pump_envelope * np.sinc(half_phase / np.pi) * np.exp(1j * half_phase)


def schmidt_purity(f):
    """Heralded purity sum(lambda_k^2) of a sampled JSA ``f`` (any normalisation)."""
    singular_values = np.linalg.svd(f, compute_uv=False)
    schmidt_weights = singular_values ** 2 / np.sum(singular_values ** 2)
    return float(np.sum(schmidt_weights ** 2))


def heralding_axis(f, ws, wi, tol=0.9):
    """Axis of the narrow photon (0 = signal, 1 = idler), judged from the FWHM of the two marginals.

    The signal is taken as the narrow arm only if its marginal is narrower than ``tol`` times the idler marginal.
    """
    intensity = np.abs(f) ** 2

    def marginal_fwhm(marginal, axis_values):
        marginal = marginal / marginal.max()
        return float(np.count_nonzero(marginal >= 0.5)) * abs(axis_values[1] - axis_values[0])

    return 0 if marginal_fwhm(intensity.sum(axis=1), ws) < tol * marginal_fwhm(intensity.sum(axis=0), wi) else 1


def filtered_purity(f, ws, wi, ws0, wi0, fw, T):
    """Purity after a Gaussian amplitude filter on the narrow arm that transmits a fraction ``T`` of the pairs.

    The filter FWHM is searched as a multiple (0.01 ... 60) of the pump FWHM ``fw``.
    Returns ``(purity, filter FWHM in rad/s, heralding axis)``; ``(nan, nan, axis)`` if no width gives ``T``.
    """
    total = float(np.sum(np.abs(f) ** 2))
    herald = heralding_axis(f, ws, wi)
    filter_axis, filter_centre = (ws, ws0) if herald == 0 else (wi, wi0)

    def filtered(width_factor):
        gate = np.exp(-(filter_axis - filter_centre) ** 2 / (2 * sigma_of(width_factor * fw) ** 2))
        return f * (gate[:, None] if herald == 0 else gate[None, :])

    transmission_excess = lambda width_factor: float(np.sum(np.abs(filtered(width_factor)) ** 2)) / total - T
    try:
        width_factor = brentq(transmission_excess, 0.01, 60.0)
    except ValueError:
        return np.nan, np.nan, herald
    return schmidt_purity(filtered(width_factor)), width_factor * fw, herald


def purity_point(mat, s, modes, lp, ls, li, L_mm, fwhm_nm, W_list=(6.0, 12.0), pixel=None, T_list=(0.9,)):
    """Purity of the source (direction ``s``, wavelengths in um) for a crystal of ``L_mm`` and a pump FWHM in nm.

    Computes the unfiltered purity in every window W of ``W_list`` (half-width W sigma), the extrapolation
    P_inf = P(W -> infinity) from the law P(W) = P_inf + C/W (least squares over the unclipped windows), and the
    filtered purity for each transmission T of ``T_list`` in the FIRST window.

    pixel: frequency step (rad/s) of the JSA grid. It must resolve the narrow arm; use at most
    (2*pi/(L*|D|))/12 with D = k_p' - k' of the broad arm (see :func:`narrow_arm_pixel`).

    Returns a dict with keys L_mm, fwhm_nm, P_<W>sig and clipped_<W>sig for each window (e.g. P_6sig),
    P_T<100 T> (e.g. P_T90) and herald_axis, and P_inf, C_per_sigma when at least two windows are unclipped.
    """
    if pixel is None:
        raise ValueError("purity_point: pixel must be given, e.g. 2*pi/(L*|D|)/12 (rad/s)")
    wp0, ws0, wi0 = (2 * np.pi * C / (lam * 1e-6) for lam in (lp, ls, li))
    fw = fw_from_nm(fwhm_nm, lp)
    sigma = sigma_of(fw)
    out = dict(L_mm=L_mm, fwhm_nm=fwhm_nm)
    fit_purities, fit_windows = [], []
    for j, W in enumerate(W_list):
        ws, wi, clipped = axes(mat, ws0, wi0, W * sigma, pixel)
        f = jsa(mat, s, modes, wp0, ws, wi, L_mm * 1e-3, fw)
        purity = schmidt_purity(f)
        out[f"P_{W:g}sig"] = purity
        out[f"clipped_{W:g}sig"] = int(clipped)
        if not clipped:
            fit_purities.append(purity); fit_windows.append(W)
        if j == 0:
            for T in T_list:
                purity_filtered, _, herald = filtered_purity(f, ws, wi, ws0, wi0, fw, T)
                out[f"P_T{int(T * 100)}"] = purity_filtered
                out["herald_axis"] = herald
    if len(fit_windows) >= 2:
        design = np.vstack([np.ones(len(fit_windows)), 1.0 / np.array(fit_windows)]).T
        (p_inf, c_per_sigma), *_ = np.linalg.lstsq(design, np.array(fit_purities), rcond=None)
        out.update(P_inf=float(p_inf), C_per_sigma=float(c_per_sigma))
    return out
