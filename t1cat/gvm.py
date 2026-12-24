"""Phase matching (PM) and group-velocity matching (GVM) along a fixed direction, and 1D solvers along a path.

Interactions are mode triples (pump, signal, idler) with the pump on the fast mode (see ``INTERACTIONS``):
type I = (f, s, s); type II = (f, s, f) and (f, f, s).

GVM functions (s/m), whose zeros are the three GVM conditions of the paper:
    g_s   = k_p' - k_s'               (signal group-velocity matched to the pump: narrow idler)
    g_i   = k_p' - k_i'               (idler matched to the pump: narrow signal)
    g_sym = k_p' - (k_s' + k_i')/2    (symmetric / extended phase matching, EPM)

The 1D solvers here follow a path of directions (a fixed azimuth, or any path given as a function) and are used by
the benchmarks to validate the 2D atlas solver (``t1cat.atlas``) and to reproduce published degenerate points.
Wavelengths in um, angles in degrees.
"""
import numpy as np
from scipy.optimize import brentq

from .optics import omega_of, k_mode, kprime, direction

#: interaction label -> (pump, signal, idler) eigenmodes
INTERACTIONS = {"I_fss": ("f", "s", "s"), "II_fsf": ("f", "s", "f"), "II_ffs": ("f", "f", "s")}

# 1D tracking: two roots on neighbouring path steps belong to the same branch if their pumps differ by less than this
_SAME_BRANCH_PUMP_UM = 0.02          # degenerate PM points (degenerate_gvm_loci_path)
_SAME_BRANCH_PUMP_UM_EPM = 0.03      # extrema of Delta k (degenerate_sym_gvm_path)
_EPM_BRACKET_UM = 0.02               # bracket half-width around the tracked extremum of Delta k


def idler(lp, ls):
    """Idler wavelength from energy conservation 1/lp = 1/ls + 1/li (um)."""
    return 1.0 / (1.0 / lp - 1.0 / ls)


def pump_wavelength(ls, li):
    """Pump wavelength from energy conservation 1/lp = 1/ls + 1/li (um)."""
    return 1.0 / (1.0 / ls + 1.0 / li)


def delta_k(mat, lp, ls, s, modes):
    """Phase mismatch k_p - k_s - k_i (1/m) along ``s``; the idler follows from energy conservation."""
    mode_p, mode_s, mode_i = modes
    li = idler(lp, ls)
    return (k_mode(mat, omega_of(lp), s, mode_p) - k_mode(mat, omega_of(ls), s, mode_s)
            - k_mode(mat, omega_of(li), s, mode_i))


def gvm(mat, lp, ls, s, modes):
    """Inverse group velocities and GVM functions along ``s``.

    Returns a dict with kp, ks, ki (k' in s/m), the GVM functions g_s, g_i, g_sym (s/m), and the GVM parameters
    D_ps_fs_mm = k_p' - k_s' and D_pi_fs_mm = k_p' - k_i' in fs/mm.
    """
    mode_p, mode_s, mode_i = modes
    li = idler(lp, ls)
    kp = kprime(mat, omega_of(lp), s, mode_p)
    ks = kprime(mat, omega_of(ls), s, mode_s)
    ki = kprime(mat, omega_of(li), s, mode_i)
    return dict(kp=kp, ks=ks, ki=ki, g_s=kp - ks, g_i=kp - ki, g_sym=kp - 0.5 * (ks + ki),
                D_ps_fs_mm=(kp - ks) * 1e12, D_pi_fs_mm=(kp - ki) * 1e12)


def _degenerate_delta_k(mat, s, modes):
    """Delta k of degenerate SPDC (ls = li = 2 lp) along ``s`` as a function of the pump wavelength."""
    return lambda lp: delta_k(mat, lp, 2 * lp, s, modes)


def _degenerate_g(mat, s, modes, which):
    """GVM function ``which`` of degenerate SPDC along ``s`` as a function of the pump wavelength."""
    return lambda lp: gvm(mat, lp, 2 * lp, s, modes)[which]


def degenerate_pumps(mat, s, modes, n=160):
    """All pump wavelengths with phase-matched degenerate SPDC along ``s`` (ls = li = 2 lp).

    Sign changes of Delta k on ``n`` pump samples between ``mat.lmin`` and ``mat.lmax / 2`` are refined by Brent.
    """
    pumps = np.linspace(mat.lmin, mat.lmax / 2, n)
    mismatch = delta_k(mat, pumps, 2 * pumps, s, modes)
    roots = []
    for j in range(n - 1):
        if np.isfinite(mismatch[j]) and np.isfinite(mismatch[j + 1]) and mismatch[j] * mismatch[j + 1] < 0:
            roots.append(brentq(_degenerate_delta_k(mat, s, modes), pumps[j], pumps[j + 1], xtol=1e-12))
    return roots


def _pump_near(mat, s, modes, guess):
    """Degenerate PM pump along ``s`` closest to ``guess``: brackets of growing half-width; None if none found."""
    mismatch = _degenerate_delta_k(mat, s, modes)
    for half_width in (0.002, 0.005, 0.01, 0.02):
        a, b = guess - half_width, guess + half_width
        if a > mat.lmin and b < mat.lmax / 2 and mismatch(a) * mismatch(b) < 0:
            return brentq(mismatch, a, b, xtol=1e-12)
    return None


def _gsym_zero_pumps(mat, s, modes, n=200):
    """Pump wavelengths where g_sym = d(Delta k_deg)/d(omega_p) = 0 along ``s`` (extrema of the degenerate Delta k)."""
    pumps = np.linspace(mat.lmin, mat.lmax / 2, n)
    g_sym = _degenerate_g(mat, s, modes, "g_sym")
    values = np.array([g_sym(lp) for lp in pumps])
    out = []
    for j in range(n - 1):
        if values[j] * values[j + 1] < 0:
            out.append(brentq(g_sym, pumps[j], pumps[j + 1], xtol=1e-12))
    return out


# ------------------------------------------------------------------------------------------------ generic path solvers
def degenerate_gvm_loci_path(mat, modes, dirfun, which="g_s", theta_grid=None):
    """Degenerate PM points along a path of directions where the GVM function ``which`` vanishes.

    The direction is ``dirfun(t)`` for a path parameter t (deg) sampled on ``theta_grid`` (default 0.5 ... 179.5 in
    steps of 0.5); e.g. the xy plane is ``dirfun = lambda phi: direction(90, phi)``.
    At every step the degenerate PM pumps are found; each is paired with the nearest pump of the previous step
    (same branch if they differ by < 20 nm), and a sign change of the GVM function along a branch is refined in t.
    Returns a list of dict(t, lp).
    """
    if theta_grid is None:
        theta_grid = np.arange(0.5, 180.0, 0.5)
    rows, previous = [], None            # previous = (t, [(lp, g), ...]) of the last path step
    for t in theta_grid:
        s = dirfun(t)
        g = _degenerate_g(mat, s, modes, which)
        current = [(lp, g(lp)) for lp in degenerate_pumps(mat, s, modes)]
        if previous is not None:
            for lp1, g1 in previous[1]:
                if not current:
                    continue
                lp2, g2 = min(current, key=lambda root: abs(root[0] - lp1))     # nearest root at this step
                if abs(lp2 - lp1) > _SAME_BRANCH_PUMP_UM or g1 * g2 >= 0:
                    continue
                root = _refine_path(mat, modes, dirfun, which, previous[0], t, lp1, lp2)
                if root is not None:
                    rows.append(root)
        previous = (t, current)
    return rows


def _refine_path(mat, modes, dirfun, which, t1, t2, lp1, lp2):
    """Zero of the GVM function on the PM branch between path steps t1 and t2 (pumps lp1, lp2); None if it fails."""
    def g_on_branch(t):
        s = dirfun(t)
        lp = _pump_near(mat, s, modes, lp1 + (lp2 - lp1) * (t - t1) / (t2 - t1))     # linear pump guess
        if lp is None:
            raise ValueError
        return gvm(mat, lp, 2 * lp, s, modes)[which]
    try:
        t = brentq(g_on_branch, t1, t2, xtol=1e-9)
    except ValueError:
        return None
    lp = _pump_near(mat, dirfun(t), modes, 0.5 * (lp1 + lp2))
    return dict(t=t, lp=lp)


def degenerate_sym_gvm_path(mat, modes, dirfun, theta_grid=None):
    """Symmetric GVM at degeneracy (EPM points) along a path of directions ``dirfun(t)``.

    On the degenerate line g_sym = d(Delta k)/d(omega_p), so the EPM points are the folds of the PM curve lp(t):
    follow the curve lp*(t) of extrema of Delta k and solve Delta k = 0 on it. Returns a list of dict(t, lp).
    """
    if theta_grid is None:
        theta_grid = np.arange(0.5, 180.0, 0.5)
    rows, previous = [], None            # previous = (t, [(lp*, Delta k at lp*), ...])
    for t in theta_grid:
        s = dirfun(t)
        current = [(lp, delta_k(mat, lp, 2 * lp, s, modes)) for lp in _gsym_zero_pumps(mat, s, modes)]
        if previous is not None:
            for lp1, dk1 in previous[1]:
                if not current:
                    continue
                lp2, dk2 = min(current, key=lambda root: abs(root[0] - lp1))
                if abs(lp2 - lp1) > _SAME_BRANCH_PUMP_UM_EPM or dk1 * dk2 >= 0:
                    continue
                t1 = previous[0]
                bracket = (min(lp1, lp2) - _EPM_BRACKET_UM, max(lp1, lp2) + _EPM_BRACKET_UM)

                def mismatch_at_extremum(t_):
                    s_ = dirfun(t_)
                    lp = brentq(_degenerate_g(mat, s_, modes, "g_sym"), *bracket, xtol=1e-12)
                    return delta_k(mat, lp, 2 * lp, s_, modes)
                try:
                    t_root = brentq(mismatch_at_extremum, t1, t, xtol=1e-9)
                except ValueError:
                    continue
                lp = brentq(_degenerate_g(mat, dirfun(t_root), modes, "g_sym"), *bracket, xtol=1e-12)
                rows.append(dict(t=t_root, lp=lp))
        previous = (t, current)
    return rows


# ------------------------------------------------------------------------------------------- fixed-azimuth versions
def degenerate_gvm_loci(mat, modes, phi_deg, which="g_s", theta_grid=None):
    """Degenerate PM points at fixed azimuth ``phi_deg`` where the GVM function ``which`` vanishes.

    Same as :func:`degenerate_gvm_loci_path` with theta as the path parameter. Returns a list of dict(theta, phi, lp).
    """
    rows = degenerate_gvm_loci_path(mat, modes, lambda theta: direction(theta, phi_deg), which, theta_grid)
    return [dict(theta=r["t"], phi=phi_deg, lp=r["lp"]) for r in rows]


def degenerate_sym_gvm(mat, modes, phi_deg, theta_grid=None):
    """EPM points (symmetric GVM at degeneracy) at fixed azimuth ``phi_deg``; list of dict(theta, phi, lp).

    Same as :func:`degenerate_sym_gvm_path` with theta as the path parameter.
    """
    rows = degenerate_sym_gvm_path(mat, modes, lambda theta: direction(theta, phi_deg), theta_grid)
    return [dict(theta=r["t"], phi=phi_deg, lp=r["lp"]) for r in rows]


def _pm_thetas(mat, lp, ls, phi_deg, modes, theta_grid):
    """All PM polar angles at fixed azimuth for the triple (lp, ls): sign changes of Delta k on ``theta_grid``."""
    mismatch = lambda theta: delta_k(mat, lp, ls, direction(theta, phi_deg), modes)
    values = np.array([mismatch(t) for t in theta_grid])
    crossings = np.where(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    return [brentq(mismatch, theta_grid[j], theta_grid[j + 1], xtol=1e-10) for j in crossings]


def nondegenerate_gvm(mat, modes, phi_deg, l_fixed, fixed_role, which, lp_grid, theta_grid=None, max_jump=1.0):
    """Nondegenerate GVM points in a fixed azimuth plane.

    One daughter wavelength is fixed (``fixed_role`` 's' or 'i': the photon on mode modes[1] or modes[2]).
    For every pump wavelength of ``lp_grid`` the collinear PM angles theta(lp) are found; branches are followed by
    continuity (|d theta| < ``max_jump`` deg), and the zeros of ``which`` (g_s, g_i or g_sym) are refined in lp.
    Returns a list of dict(theta, phi, lp, ls, li).
    """
    theta_grid = np.arange(0.05, 90.0, 0.1) if theta_grid is None else theta_grid
    if fixed_role == "s":
        daughters = lambda lp: (l_fixed, idler(lp, l_fixed))
    else:
        daughters = lambda lp: (idler(lp, l_fixed), l_fixed)

    def g_at(lp, theta):
        ls, _ = daughters(lp)
        return gvm(mat, lp, ls, direction(theta, phi_deg), modes)[which]

    def pm_theta_near(lp, theta_guess):
        """PM angle of pump ``lp`` closest to ``theta_guess`` (searched within +-2 deg)."""
        ls, _ = daughters(lp)
        thetas = _pm_thetas(mat, lp, ls, phi_deg, modes, np.arange(theta_guess - 2, theta_guess + 2, 0.05))
        return min(thetas, key=lambda q: abs(q - theta_guess))

    out, previous = [], None             # previous = (lp, [(theta, g), ...])
    for lp in lp_grid:
        ls, li = daughters(lp)
        if ls <= 0 or li <= 0:
            previous = None; continue
        current = [(theta, g_at(lp, theta)) for theta in _pm_thetas(mat, lp, ls, phi_deg, modes, theta_grid)]
        if previous is not None:
            lp0, branches0 = previous
            for theta0, g0 in branches0:
                match = [r for r in current if abs(r[0] - theta0) < max_jump]
                if not match:
                    continue
                _, g1 = min(match, key=lambda r: abs(r[0] - theta0))
                if np.sign(g0) == np.sign(g1):
                    continue
                lp_root = brentq(lambda x, guess=theta0: g_at(x, pm_theta_near(x, guess)), lp0, lp, xtol=1e-10)
                ls_root, li_root = daughters(lp_root)
                out.append(dict(theta=pm_theta_near(lp_root, theta0), phi=phi_deg, lp=lp_root, ls=ls_root, li=li_root))
        previous = (lp, current)
    return out
