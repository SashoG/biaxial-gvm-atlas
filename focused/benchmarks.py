"""Tests of focus.py: Bennink 2010 without walk-off, closed-form singles against quadrature, frame invariance,
plane-wave limit against Table 3. Run:  python benchmarks.py   (prints the numbers quoted in the paper, Sec. S8)."""
import sources                      # first: sets the import path of t1cat

import numpy as np
from scipy.optimize import minimize

import focus
from focus import Wave, Beam, nodes, overlap, pair_amplitude, singles_matrix, singles_density, evaluate

L = 10e-3
kp = 2 * np.pi * 1.8 / 0.775e-6
mk = lambda ks, t=(0, 0, 0): [Wave(0, 1.8, k, np.array([tt, 0.0]), abs(tt)) for k, tt in zip(ks, t)]
w_of = lambda xi, k: np.sqrt(L / (k * xi))

# 1. peak of |Phi|^2: xi = 2.84 for all beams, dk L = -1.04 pi (Bennink Eqs. 29-30); value 1.068 (2/pi) L k_s k_i / k_p
wv = mk((kp, kp / 2, kp / 2))
def negpeak(p):
    b = [Beam(w_of(x, w.k)) for x, w in zip(p[:3], wv)]
    return -abs(pair_amplitude(np.array([p[3] / L]), L, wv, b, 200)[0]) ** 2
r = minimize(negpeak, [2.5, 2.5, 2.5, 3.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-12))
print("1. optimum xi_p, xi_s, xi_i:", r.x[:3].round(3), " dk L / pi =", round(r.x[3] / np.pi, 3),
      " |Phi|^2 / (L k_s k_i / k_p) =", round(-r.fun / (L * wv[1].k * wv[2].k / wv[0].k), 4))

# 2. heralding efficiency integrated over dk (Parseval), equal focal parameters: 0.75 at degeneracy (Bennink Eq. 55)
z, wz = nodes(L, 400)
for xi in (0.1, 1.0, 2.84):
    b = [Beam(w_of(xi, w.k)) for w in wv]
    print(f"2. xi = {xi}: eta = {np.sum(wz * abs(overlap(z, wv, b)) ** 2) / np.sum(wz * np.diag(singles_matrix(z, wv, b, 1)).real):.4f}")

# 3. closed-form G(z, z') against FFT quadrature over the partner's transverse wave vectors (walk-off, offsets, shifted foci)
tw = [Wave(0, 1.8, 2 * np.pi * 1.8 / 0.79e-6, np.array([0.03, -0.01]), 0), Wave(0, 1.8, 2 * np.pi * 1.8 / 1.61e-6, np.array([0.0, 0.02]), 0),
      Wave(0, 1.8, 2 * np.pi * 1.8 / 1.55e-6, np.array([0.04, 0.0]), 0)]
tb = [Beam(40e-6, 1e-3, (5e-6, 0)), Beam(35e-6, -2e-3, (0, -8e-6)), Beam(50e-6, 0.5e-3, (10e-6, 4e-6))]
zz = np.array([-3e-3, 1e-3, 4e-3])
def brute(collected):
    free = 3 - collected
    x = np.linspace(-600e-6, 600e-6, 1201); dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="ij")
    q = 2 * np.pi * np.fft.fftfreq(len(x), dx)
    QX, QY = np.meshgrid(q, q, indexing="ij")
    cs = []
    for zv in zz:
        def u(b, w):
            (A1, N1), (A2, N2) = focus._A(b, w, zv, 0), focus._A(b, w, zv, 1)
            return N1 * N2 * np.exp(-A1 * (X - b.a[0] - w.t[0] * zv) ** 2 - A2 * (Y - b.a[1] - w.t[1] * zv) ** 2)
        c = np.fft.fft2(u(tb[0], tw[0]) * np.conj(u(tb[collected], tw[collected]))) * dx * dx / (2 * np.pi)
        wf = tw[free]
        cs.append(c * np.exp(1j * (QX * wf.t[0] + QY * wf.t[1] + (QX ** 2 + QY ** 2) / (2 * wf.k)) * zv))
    dq = q[1] - q[0]
    return np.array([[np.sum(a * np.conj(b)) * dq * dq for b in cs] for a in cs])
for c in (1, 2):
    print(f"3. collected = {c}: max |G_closed / G_quadrature - 1| = {np.abs(singles_matrix(zz, tw, tb, c) / brute(c) - 1).max():.1e}")

# 3b. the same with elliptical beams (separate waists along the two transverse axes), and the pair overlap O(z)
tb_round = tb
tb = [Beam((40e-6, 90e-6), 1e-3, (5e-6, 0)), Beam((35e-6, 70e-6), -2e-3, (0, -8e-6)), Beam((80e-6, 50e-6), 0.5e-3, (10e-6, 4e-6))]
for c in (1, 2):
    print(f"3b. elliptical, collected = {c}: max |G_closed / G_quadrature - 1| = {np.abs(singles_matrix(zz, tw, tb, c) / brute(c) - 1).max():.1e}")
x = np.linspace(-600e-6, 600e-6, 1201); X, Y = np.meshgrid(x, x, indexing="ij")
def u(b, w, zv):
    (A1, N1), (A2, N2) = focus._A(b, w, zv, 0), focus._A(b, w, zv, 1)
    return N1 * N2 * np.exp(-A1 * (X - b.a[0] - w.t[0] * zv) ** 2 - A2 * (Y - b.a[1] - w.t[1] * zv) ** 2)
num = np.array([np.sum(u(tb[0], tw[0], zv) * np.conj(u(tb[1], tw[1], zv) * u(tb[2], tw[2], zv))) * (x[1] - x[0]) ** 2 for zv in zz])
print(f"3b. elliptical: max |O_closed / O_quadrature - 1| = {np.abs(overlap(zz, tw, tb) / num - 1).max():.1e};",
      f"mode power: {np.sum(abs(u(tb[0], tw[0], 1e-3)) ** 2) * (x[1] - x[0]) ** 2:.6f}")
tb = tb_round

# 4. the same extra walk-off on all three waves (a tilted frame) changes nothing
b0 = [Beam(40e-6), Beam(45e-6), Beam(50e-6)]
dkt = np.linspace(-800, 800, 5)
tw2 = [Wave(0, w.n, w.k, w.t + np.array([0.025, 0.013]), 0) for w in tw]
print("4. common walk-off: max relative change of the singles",
      f"{max(np.abs(singles_density(dkt, L, tw2, b0, c, 300) / singles_density(dkt, L, tw, b0, c, 300) - 1).max() for c in (1, 2)):.1e}")

# 5. plane-wave limit of the CTA xy source against Table 3 (P_6sig)
d = sources.prepared("CTA", "xy")
r = evaluate(d["src"], d["waves"], [Beam(5e-3)] * 3, d["grid"], singles=False)
print("5. CTA xy, 5-mm waists: purity", round(r["purity"], 5), " Table 3 P_6sig:", round(float(d["row"].P_6sig), 5),
      " (pump transform-limited at the crystal centre:",
      round(evaluate(d["src"], d["waves"], [Beam(5e-3)] * 3, d["grid"], singles=False, pump_tl_at="centre")["purity"], 5), ")")
