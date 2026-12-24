"""2D solvers: directions (theta, phi) with collinear phase matching and one GVM condition.

The atlas problem: for a wavelength pair (lambda_s, lambda_i) and an interaction (eigenmodes of pump, signal, idler),
find every direction where

    Delta k = k_p - k_s - k_i = 0     and     g = 0,   g one of g_s = k_p' - k_s', g_i = k_p' - k_i',
                                                         g_sym = k_p' - (k_s' + k_i')/2   (see ``t1cat.gvm``).

Two equations in two unknowns give isolated solution directions. Hence, in the (lambda_s, lambda_i) plane, the
off-plane solutions cover AREAS (bands), while the solutions in the principal planes form CURVES (band edges).

Symmetry: the indices, hence Delta k and every k', have mmm symmetry for every crystal class, so the search runs
over one octant theta, phi in [0, 90] deg. The d tensor of classes 2 and m (BiBO, YCOB) has lower symmetry:
d_eff is evaluated for the inequivalent sign variants of the direction and the largest |d_eff| is reported.

Method (``solve_pair``): Delta k and g on a (theta, phi) mesh, vectorised; mesh triangles where both zero contours
cross give candidates by linear interpolation; each candidate is refined by a 2x2 Newton iteration in (theta, phi).

The module also holds the small solvers shared by the analysis scripts in ``atlas/``: the fixed-cut solver
(``solve_fixed_cut``: wavelengths for a given direction), a generic 2x2 Newton iteration (``newton_2d``), and
``describe_direction`` (d_eff, walk-off and GVM parameters of a solution).
"""
import numpy as np

from .gvm import pump_wavelength
from .optics import n_mode, deff, walkoffs, C

#: the three GVM conditions, as keys of the dict returned by :func:`phase_mismatch_and_gvm`
COND = ("g_s", "g_i", "g_sym")

# Newton acceptance: |Delta k| < 1e-2 1/m (|Delta k| L < 1e-4 rad for L = 10 mm) and |g| < 1e-2 fs/mm
_DK_TOL_PER_M = 1e-2
_G_TOL_FS_PER_MM = 1e-2
# two refined solutions closer than this in both angles (deg) are the same solution
_DUPLICATE_DEG = 0.05


def direction_vectors(theta_deg, phi_deg):
    """Unit direction vectors for arrays of angles (deg); shape (3, *theta.shape).

    Vectorised counterpart of ``t1cat.optics.direction``; for a single direction use
    ``direction_vectors(np.array(theta), np.array(phi)).ravel()``.
    """
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta) * np.ones_like(phi)])


def _k_and_kprime(mat, lam, s, mode, rel=2e-4):
    """k (1/m) and k' = dk/domega (s/m) at one wavelength ``lam`` (um), for direction array ``s`` of shape (3, ...).

    k' by 4th-order central differences with step ``rel * omega``; k is the centre sample of the same stencil.
    """
    omega = 2 * np.pi * C / (lam * 1e-6)
    h = rel * omega
    k_samples = []
    for m in (-2, -1, 0, 1, 2):
        omega_m = omega + m * h
        k_samples.append(n_mode(mat, 2 * np.pi * C / omega_m * 1e6, s, mode) * omega_m / C)
    k_prime = (k_samples[0] - 8 * k_samples[1] + 8 * k_samples[3] - k_samples[4]) / (12 * h)
    return k_samples[2], k_prime


def phase_mismatch_and_gvm(mat, lp, ls, li, s, modes):
    """Phase mismatch and GVM along direction(s) ``s`` (shape (3,) or (3, ...)) for the triple (lp, ls, li) in um.

    Returns ``(delta_k, g, (D_ps, D_pi))``:
        delta_k      k_p - k_s - k_i (1/m);
        g            dict of the GVM functions g_s, g_i, g_sym (s/m);
        D_ps, D_pi   k_p' - k_s' and k_p' - k_i' (s/m); multiply by 1e12 for fs/mm.
    """
    mode_p, mode_s, mode_i = modes
    k_p, kprime_p = _k_and_kprime(mat, lp, s, mode_p)
    k_s, kprime_s = _k_and_kprime(mat, ls, s, mode_s)
    k_i, kprime_i = _k_and_kprime(mat, li, s, mode_i)
    g = dict(g_s=kprime_p - kprime_s, g_i=kprime_p - kprime_i, g_sym=kprime_p - 0.5 * (kprime_s + kprime_i))
    return k_p - k_s - k_i, g, (kprime_p - kprime_s, kprime_p - kprime_i)


#: former name of :func:`phase_mismatch_and_gvm` (kept for existing scripts)
fields = phase_mismatch_and_gvm


def pm_gvm_residual(mat, modes, cond, lp, ls, li, s):
    """Scaled residual [Delta k in 1/cm, g_cond in fs/mm] at one direction ``s`` (3,), for Newton iterations."""
    delta_k, g, _ = phase_mismatch_and_gvm(mat, lp, ls, li, s, modes)
    return np.array([float(delta_k) * 1e-2, float(g[cond]) * 1e12])


def _triangle_zero_candidates(F, G, th, ph):
    """Candidate common zeros of two fields F, G sampled on the mesh th x ph (``indexing='ij'``).

    Each mesh cell is split into two triangles; on a triangle where both F and G change sign, the linear
    interpolants are solved in barycentric coordinates and the point is kept if it lies inside the triangle.
    Returns a list of (th, ph) tuples.
    """
    out = []
    T, P = np.meshgrid(th, ph, indexing="ij")
    triangles = [((0, 0), (1, 0), (0, 1)), ((1, 1), (0, 1), (1, 0))]     # vertex offsets (i, j) in a cell
    n0, n1 = F.shape
    for (a0, a1), (b0, b1), (c0, c1) in triangles:
        vertex = lambda d0, d1: (slice(d0, n0 - 1 + d0), slice(d1, n1 - 1 + d1))   # that vertex of every cell
        Fa, Fb, Fc = F[vertex(a0, a1)], F[vertex(b0, b1)], F[vertex(c0, c1)]
        Ga, Gb, Gc = G[vertex(a0, a1)], G[vertex(b0, b1)], G[vertex(c0, c1)]
        # quick reject: both fields must change sign on the triangle
        ok = (np.minimum(np.minimum(Fa, Fb), Fc) <= 0) & (np.maximum(np.maximum(Fa, Fb), Fc) >= 0)
        ok &= (np.minimum(np.minimum(Ga, Gb), Gc) <= 0) & (np.maximum(np.maximum(Ga, Gb), Gc) >= 0)
        for i, j in zip(*np.nonzero(ok)):
            # barycentric coordinates: X = a + u (b - a) + v (c - a)
            M = np.array([[Fb[i, j] - Fa[i, j], Fc[i, j] - Fa[i, j]], [Gb[i, j] - Ga[i, j], Gc[i, j] - Ga[i, j]]])
            if abs(np.linalg.det(M)) < 1e-300:
                continue
            u, v = np.linalg.solve(M, [-Fa[i, j], -Ga[i, j]])
            if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
                continue
            ta, pa = T[i + a0, j + a1], P[i + a0, j + a1]
            tb, pb = T[i + b0, j + b1], P[i + b0, j + b1]
            tc, pc = T[i + c0, j + c1], P[i + c0, j + c1]
            out.append((ta + u * (tb - ta) + v * (tc - ta), pa + u * (pb - pa) + v * (pc - pa)))
    return out


def refine_direction(mat, lp, ls, li, modes, cond, theta, phi, step, it=12):
    """Newton refinement of a direction (theta, phi) with Delta k = 0 and g_cond = 0 for fixed wavelengths.

    The 2x2 Jacobian is a central difference (0.1 mdeg); each step is clipped to ``step`` deg and the angles are kept
    in the octant [0, 90]. The update is a least-squares solve of the scaled system, because in a principal plane
    dF/dphi = dG/dphi = 0 (mmm symmetry) and the Jacobian has rank 1.
    Returns the converged (theta, phi) array, or None if the tolerances are not met after ``it`` iterations.
    """
    def residual(theta_, phi_):
        delta_k, g, _ = phase_mismatch_and_gvm(mat, lp, ls, li, direction_vectors(np.array(theta_), np.array(phi_)), modes)
        return np.array([float(delta_k), float(g[cond])])
    x = np.array([theta, phi], float)
    scale = None                          # residual at the start point; makes both equations O(1)
    for _ in range(it):
        f = residual(*x)
        if scale is None:
            scale = np.abs(f) + 1e-30
        h = 1e-4
        J = np.column_stack([(residual(x[0] + h, x[1]) - residual(x[0] - h, x[1])) / (2 * h),
                             (residual(x[0], x[1] + h) - residual(x[0], x[1] - h)) / (2 * h)])
        dx = np.linalg.lstsq(J / scale[:, None], -f / scale, rcond=1e-10)[0]
        dx = np.clip(dx, -step, step)
        x = x + dx
        x[0] = min(max(x[0], 0.0), 90.0)
        x[1] = min(max(x[1], 0.0), 90.0)
        if np.all(np.abs(dx) < 1e-7):
            break
    f = residual(*x)
    if abs(f[0]) < _DK_TOL_PER_M and abs(f[1]) * 1e12 < _G_TOL_FS_PER_MM:
        return x
    return None


def sign_variants(theta, phi):
    """The four direction vectors (+-x, +-y, +-z sign flips of one component) that are equivalent for the indices
    but not necessarily for d_eff in classes 2 and m. Index k of this list is ``deff_variant`` in the atlas files."""
    s = direction_vectors(np.array(theta), np.array(phi)).ravel()
    return [s, s * [-1, 1, 1], s * [1, -1, 1], s * [1, 1, -1]]


def _plane_label(theta, phi):
    """'xz', 'yz', 'xy', 'z' (on the z axis) or 'off' for a direction in the octant (1 mdeg tolerance)."""
    if phi < 1e-3:
        return "xz"
    if phi > 90 - 1e-3:
        return "yz"
    if theta > 90 - 1e-3:
        return "xy"
    if theta < 1e-3:
        return "z"
    return "off"


def solve_pair(mat, ls, li, modes, conds=COND, dth=2.0, dph=2.0, with_deff=True):
    """Every direction in the octant with PM and each GVM condition of ``conds``, for one pair (ls, li) in um.

    Args:
        mat, modes: material and mode triple (pump, signal, idler).
        dth, dph: mesh steps in theta and phi (deg) for the candidate search.
        with_deff: also compute max |d_eff| over the sign variants and the largest walk-off.

    Returns one dict per solution with keys cond, lp, ls, li, theta, phi, D_ps, D_pi (fs/mm), plane and, with
    ``with_deff``, deff (pm/V), deff_variant (index into :func:`sign_variants`) and rho_max (mrad).
    These are the columns of the atlas CSV files.
    """
    lp = pump_wavelength(ls, li)
    th = np.arange(0.0, 90.0 + 1e-9, dth)
    ph = np.arange(0.0, 90.0 + 1e-9, dph)
    T, P = np.meshgrid(th, ph, indexing="ij")
    delta_k, g, _ = phase_mismatch_and_gvm(mat, lp, ls, li, direction_vectors(T, P), modes)
    rows = []
    for cond in conds:
        solutions = []
        for theta0, phi0 in _triangle_zero_candidates(delta_k, g[cond], th, ph):
            x = refine_direction(mat, lp, ls, li, modes, cond, theta0, phi0, step=max(dth, dph))
            if x is None:
                continue
            if any(abs(x[0] - y[0]) < _DUPLICATE_DEG and abs(x[1] - y[1]) < _DUPLICATE_DEG for y in solutions):
                continue
            solutions.append(x)
        for theta, phi in solutions:
            s = direction_vectors(np.array(theta), np.array(phi)).ravel()
            _, _, (d_ps, d_pi) = phase_mismatch_and_gvm(mat, lp, ls, li, s, modes)
            row = dict(cond=cond, lp=lp, ls=ls, li=li, theta=theta, phi=phi,
                       D_ps=float(d_ps) * 1e12, D_pi=float(d_pi) * 1e12, plane=_plane_label(theta, phi))
            if with_deff and mat.d is not None:
                deffs = [deff(mat, lp, ls, li, v, *modes) for v in sign_variants(theta, phi)]
                best = int(np.argmax(np.abs(deffs)))
                row.update(deff=abs(deffs[best]), deff_variant=best)
                row["rho_max"] = max(walkoffs(mat, lp, ls, li, s, *modes)) * 1e3
            rows.append(row)
    return rows


#: principal plane -> (theta, phi) as functions of the angle t along the plane (theta for xz/yz, phi for xy)
PLANES = {"xz": lambda t: (t, 0.0 * t), "yz": lambda t: (t, 90.0 + 0.0 * t), "xy": lambda t: (90.0 + 0.0 * t, t)}


def plane_curves(mat, modes, cond, grid, plane, dt=1.0):
    """PM + GVM curves of one principal plane in the (ls, li) plane.

    For each ls of ``grid`` the zero contours of (Delta k, g_cond) on the mesh (li in ``grid``) x (t in steps of
    ``dt``) are intersected, t being the angle along the plane (see ``PLANES``). Linear interpolation only: for the
    figures and for the comparison of the band edges with the principal planes.
    Returns a list of (ls, li, t).
    """
    t = np.arange(0.0, 90.0 + 1e-9, dt)
    s = direction_vectors(*PLANES[plane](t))
    points = []
    for ls in grid:
        mismatch = np.full((len(grid), len(t)), np.nan); g_cond = np.full_like(mismatch, np.nan)
        for row, li in enumerate(grid):
            lp = pump_wavelength(ls, li)
            if lp < mat.lmin:
                continue
            delta_k, g, _ = phase_mismatch_and_gvm(mat, lp, ls, li, s, modes)
            mismatch[row], g_cond[row] = delta_k, g[cond]
        for li, angle in _triangle_zero_candidates(mismatch, g_cond, grid, t):
            points.append((ls, li, angle))
    return points


# ------------------------------------------------------------------------------- shared by the scripts in atlas/
def newton_2d(residual, x0, steps, max_step, tol, max_iter):
    """Newton iteration for a 2x2 system with a forward-difference Jacobian.

    Args:
        residual: function of the 2-vector x returning a 2-vector.
        x0: start point.
        steps: finite-difference step of each unknown.
        max_step: largest update of each unknown per iteration.
        tol: convergence when |residual| < tol component-wise (checked before each update).
        max_iter: maximum number of iterations.
    Returns ``(x, converged)``; x is the last iterate.
    """
    x = np.array(x0, float)
    max_step = np.asarray(max_step, float)
    for _ in range(max_iter):
        f = residual(x)
        if np.all(np.abs(f) < tol):
            return x, True
        jacobian = []
        for k, h in enumerate(steps):
            shifted = x.copy(); shifted[k] += h
            jacobian.append((residual(shifted) - f) / h)
        x = x + np.clip(np.linalg.lstsq(np.column_stack(jacobian), -f, rcond=None)[0], -max_step, max_step)
    return x, False


def solve_fixed_cut(mat, modes, cond, theta, phi, ls0, li0, it=30):
    """Wavelength pair (ls, li) with Delta k = 0 and g_cond = 0 at a FIXED direction (theta, phi), from (ls0, li0).

    This is a crystal with a given cut and a tunable pump. Newton with a central-difference Jacobian (0.1 nm) and
    steps clipped to 50 nm. Returns the array (ls, li), or None if it does not converge to |Delta k| < 1e-4 1/cm and
    |g| < 1e-2 fs/mm, or leaves the physical range (wavelengths > 0.3 um).
    """
    s = direction_vectors(np.array(theta), np.array(phi)).ravel()

    def residual(pair):
        ls, li = pair
        return pm_gvm_residual(mat, modes, cond, pump_wavelength(ls, li), ls, li, s)

    x = np.array([ls0, li0], float)
    for _ in range(it):
        f = residual(x)
        h = 1e-4
        J = np.column_stack([(residual(x + [h, 0]) - residual(x - [h, 0])) / (2 * h),
                             (residual(x + [0, h]) - residual(x - [0, h])) / (2 * h)])
        dx = np.clip(np.linalg.solve(J, -f), -0.05, 0.05)
        x = x + dx
        if np.all(np.abs(dx) < 1e-8):
            break
    f = residual(x)
    if abs(f[0]) < 1e-4 and abs(f[1]) < 1e-2 and np.all(x > 0.3):
        return x
    return None


def describe_direction(mat, modes, cond, lp, ls, li, theta, phi):
    """Properties of a source at direction (theta, phi): the row format of the analysis tables.

    Returns dict(cond, lp, ls, li, theta, phi, D_ps, D_pi (fs/mm), deff = max |d_eff| over the sign variants (pm/V),
    rho_max = largest walk-off of the three waves (mrad)).
    """
    s = direction_vectors(np.array(theta), np.array(phi)).ravel()
    _, _, (d_ps, d_pi) = phase_mismatch_and_gvm(mat, lp, ls, li, s, modes)
    deffs = [deff(mat, lp, ls, li, v, *modes) for v in sign_variants(theta, phi)]
    return dict(cond=cond, lp=lp, ls=ls, li=li, theta=theta, phi=phi, D_ps=float(d_ps) * 1e12, D_pi=float(d_pi) * 1e12,
                deff=float(np.max(np.abs(deffs))), rho_max=max(walkoffs(mat, lp, ls, li, s, *modes)) * 1e3)
