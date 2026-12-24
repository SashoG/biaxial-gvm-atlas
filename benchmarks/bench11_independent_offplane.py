"""Bench 11: independent check of off-plane, nondegenerate GVM points (Tables 3 and 4 of the paper).

The atlas and Tables 3 and 4 rest on t1cat.optics (Fresnel quadratic for n, 4th-order differences for k') and on the
t1cat solvers. Here the same physics is recomputed with separate code that shares only the principal indices
n_x, n_y, n_z(lambda) (validated in Tables S1 and S2):
  * indices: eigenvalues of the 3x3 impermeability tensor projected on the plane normal to s (not the quadratic);
  * k' = dk/domega: Richardson extrapolation of central differences (not the 4th-order stencil);
  * roots: scipy.optimize.fsolve on (ls, li) at the FIXED direction of the point (not the angle solvers);
  * d_eff: unit D vectors from the 3x3 eigenvectors; largest |d_eff| over the mirror-image directions;
  * walk-off: angle between s and the Poynting vector E x H with E = eta D.
Test points: the 11 rows of Table 3 and 12 random off-plane points (>2 deg from every plane) per crystal from the
type-II k_p'=k_s' atlas (fixed seed). PASS if, at the stored direction, the re-solved (ls, li) agree within 0.05 nm,
and |d_eff| and rho within 0.5 % (rows with |d_eff| > 0.1 pm/V)."""
import os, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import fsolve
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t1cat.materials import REGISTRY

C0 = 299792458.0
MODES = ("f", "s", "f")                     # type II fsf: pump fast, signal slow, idler fast
RES = Path(os.environ.get("T1_RESULTS", ROOT / "results")) / "atlas"


def s_of(th, ph):
    t, p = np.radians(th), np.radians(ph)
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def modes3(mat, lam, s):
    """(n, D) for the fast and slow modes from the projected impermeability tensor."""
    eta = np.diag(1.0 / np.array([float(v) for v in mat.nxyz(lam)]) ** 2)
    P = np.eye(3) - np.outer(s, s)
    w, V = np.linalg.eigh(P @ eta @ P)
    k = np.argsort(np.abs(V.T @ s))[:2]     # drop the eigenvector along s (eigenvalue 0)
    (u1, u2), (D1, D2) = w[k], V[:, k].T
    if u1 < u2:                              # larger 1/n^2 -> smaller n -> fast
        u1, u2, D1, D2 = u2, u1, D2, D1
    return {"f": (1 / np.sqrt(u1), D1), "s": (1 / np.sqrt(u2), D2)}


def k_of(mat, w, s, m):
    return modes3(mat, 2 * np.pi * C0 / w * 1e6, s)[m][0] * w / C0


def kp_of(mat, w, s, m):
    d = lambda h: (k_of(mat, w + h, s, m) - k_of(mat, w - h, s, m)) / (2 * h)
    h = 2e-4 * w
    return (4 * d(h / 2) - d(h)) / 3


def residual(mat, s, x):
    ls, li = x
    lp = 1 / (1 / ls + 1 / li)
    wp, ws, wi = (2 * np.pi * C0 / (l * 1e-6) for l in (lp, ls, li))
    dk = k_of(mat, wp, s, MODES[0]) - k_of(mat, ws, s, MODES[1]) - k_of(mat, wi, s, MODES[2])
    g = kp_of(mat, wp, s, MODES[0]) - kp_of(mat, ws, s, MODES[1])
    return [dk * 1e-2, g * 1e12]             # 1/cm, fs/mm


def deff_rho(mat, lp, ls, li, th, ph):
    best, rho = 0.0, 0.0
    for flip in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)):   # directions with the same indices (mirror images)
        s = s_of(th, ph) * flip
        D = [modes3(mat, l, s)[m][1] for l, m in zip((lp, ls, li), MODES)]
        v = float(np.einsum("i,ijk,j,k->", D[0], mat.d, D[1], D[2]))
        best = max(best, abs(v))
    s = s_of(th, ph)
    for l, m in zip((lp, ls, li), MODES):
        n, D = modes3(mat, l, s)[m]
        eta = np.diag(1.0 / np.array([float(v) for v in mat.nxyz(l)]) ** 2)
        E = eta @ D
        S = np.cross(E, np.cross(s, E))
        rho = max(rho, np.arccos(min(1.0, abs(S @ s) / np.linalg.norm(S))) * 1e3)     # mrad
    return best, rho


def points():
    t5 = pd.read_csv(RES / "table5_points.csv")
    rows = [dict(src=f"Table 3 {r.material} {r.edge}", material=r.material, theta=r.theta, phi=r.phi, ls=r.ls, li=r.li,
                 deff=r.deff, rho=r.rho_max) for _, r in t5.iterrows()]
    for m in ("KTP", "RTP", "KTA", "RTA", "CTA", "LBO", "BiBO", "YCOB"):
        f = RES / f"{m}__II_fsf.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[(d.cond == "g_s") & (d.theta > 2) & (d.theta < 88) & (d.phi % 90 > 2) & (d.phi % 90 < 88) & (d.deff.abs() > 0.1)]
        for _, r in d.sample(min(12, len(d)), random_state=11).iterrows():
            rows.append(dict(src=f"atlas {m}", material=m, theta=r.theta, phi=r.phi, ls=r.ls, li=r.li, deff=abs(r.deff), rho=r.rho_max))
    return rows


if __name__ == "__main__":
    ok, n, worst = True, 0, dict(dl=0.0, dd=0.0, dr=0.0)
    for p in points():
        mat = REGISTRY[p["material"]]
        s = s_of(p["theta"], p["phi"])
        x = fsolve(lambda x: residual(mat, s, x), [p["ls"] + 0.003, p["li"] - 0.003], xtol=1e-12)
        conv = np.all(np.abs(residual(mat, s, x)) < [1e-6, 1e-5])
        ls, li = x
        lp = 1 / (1 / ls + 1 / li)
        de, rh = deff_rho(mat, lp, ls, li, p["theta"], p["phi"])
        dl = max(abs(ls - p["ls"]), abs(li - p["li"])) * 1e3
        dd = abs(de / p["deff"] - 1) * 100 if p["deff"] > 0.1 else 0.0
        dr = abs(rh / p["rho"] - 1) * 100
        good = conv and dl < 0.05 and dd < 0.5 and dr < 0.5
        ok &= good; n += 1
        worst = {k: max(worst[k], v) for k, v in (("dl", dl), ("dd", dd), ("dr", dr))}
        print(f"{p['src']:22s} th={p['theta']:7.3f} ph={p['phi']:7.3f}  ls {p['ls']:.5f}/{ls:.5f}  li {p['li']:.5f}/{li:.5f}  "
              f"dlam={dl:.4f} nm  deff {p['deff']:.3f}/{de:.3f}  rho {p['rho']:.2f}/{rh:.2f}  {'ok' if good else 'FAIL'}")
    print(f"worst: dlambda {worst['dl']:.4f} nm, d_eff {worst['dd']:.3f} %, rho {worst['dr']:.3f} %")
    print(f"BENCH11 {n} points:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
