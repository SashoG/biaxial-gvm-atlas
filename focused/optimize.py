"""Continuous optimum of the waists: the brightest configuration (largest R_c) whose symmetric heralding efficiency
sqrt(eta_s eta_i) is at least a threshold, for round beams (3 waists) and elliptical beams (6 waists: along the
walk-off axis and normal to it, for the pump and the two collection modes).

Method: SLSQP with central-difference gradients on the logarithms of the waists, bounds 20 um - 3 mm, started from several points and restarted from
its own result until the rate changes by less than 0.01 %; the search runs at a reduced resolution (nz = 128,
n_table = 1001), and the best point is then optimized again at the full resolution of the scans
(nz = 400, n_table = 3001), at which the reported values are computed.

Run:  python optimize.py          (about 15 min on 4 cores; writes results/focused/focus_optimum.csv and focus_optimum_log.csv)
      python optimize.py figure   (then; five more thresholds for the elliptical KTP curve, focus_optimum_curve.csv)
      python optimize.py curves   (then; the other thresholds of the curves of the figure, focus_optimum_curves.csv)
"""
from multiprocessing import Pool

import sources                      # first: sets the import path of t1cat
from t1cat.paths import focused_dir, worker_count

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = focused_dir()
BOUNDS_UM = (20.0, 3000.0)
CASES = {"CTA_xy_walkoff": dict(name="CTA", edge="xy"),
         "CTA_xy_nowalkoff": dict(name="CTA", edge="xy", walkoff=False),
         "KTP_xz_walkoff": dict(name="KTP", edge="xz"),
         "KTP_xz_nowalkoff": dict(name="KTP", edge="xz", walkoff=False),
         "KTP_xz_walkoff_L3mm": dict(name="KTP", edge="xz", L=3e-3, fwhm_nm=17.5)}


def walkoff_axis(base):
    """Index (0: e1, 1: e2) of the transverse axis along which the waves walk off (with walk-off switched on)."""
    waves = sources.prepared(**dict(base, walkoff=True))["waves"]
    spread = [np.ptp([w.t[a] for w in waves]) for a in (0, 1)]
    return int(np.argmax(spread))


def beams_of(x, elliptical, axis):
    """Waists (m) from the log-waists x: round (w_p, w_s, w_i) or elliptical (along-walk-off x 3, normal x 3)."""
    w = np.exp(x) * 1e-6
    if not elliptical:
        return dict(w_p=float(w[0]), w_s=float(w[1]), w_i=float(w[2]))
    pair = lambda along, normal: (along, normal) if axis == 0 else (normal, along)
    return dict(w_p=pair(w[0], w[3]), w_s=pair(w[1], w[4]), w_i=pair(w[2], w[5]))


def optimum(job):
    """job = dict(case, thr, elliptical, starts=[log-waist vectors]). Returns (result row, log of all runs)."""
    case, thr, elliptical = job["case"], job["thr"], job["elliptical"]
    base = CASES[case]
    axis = walkoff_axis(base)
    cache = {}

    def ev(x, full=False):
        key = (tuple(np.round(x, 9)), full)
        if key not in cache:
            res = {} if full else dict(nz=128, n_table=1001)
            cache[key] = sources.run(dict(base, **beams_of(x, elliptical, axis), **res))
        return cache[key]

    f = lambda x, full=False: -np.log(ev(x, full)["R_c"])
    g = lambda x, full=False: 0.5 * np.log(ev(x, full)["eta_s"] * ev(x, full)["eta_i"]) - np.log(thr)
    lo, hi = np.log(BOUNDS_UM)

    def grad(fun):                                    # central differences in the log-waists (step 0.2 %)
        def d(x, full=False, h=2e-3):
            out = np.empty(len(x))
            for j in range(len(x)):
                e = np.zeros(len(x)); e[j] = h
                out[j] = (fun(x + e, full) - fun(x - e, full)) / (2 * h)
            return out
        return d

    df, dg = grad(f), grad(g)
    runs, best = [], None
    for start in job["starts"]:
        x = np.clip(np.asarray(start, float), lo, hi)
        previous = np.inf
        for restart in range(4):
            r = minimize(f, x, jac=df, method="SLSQP", bounds=[(lo, hi)] * len(x),
                         constraints=[dict(type="ineq", fun=g, jac=dg)], options=dict(maxiter=40, ftol=1e-7))
            x = np.clip(r.x, lo, hi)
            feasible = g(x) > -1e-5
            runs.append(dict(case=case, thr=thr, elliptical=elliptical, restart=restart, success=bool(r.success),
                             feasible=bool(feasible), R_c=ev(x)["R_c"], eta_sym=thr * np.exp(g(x)),
                             **{f"x{i}_um": float(np.exp(v)) for i, v in enumerate(x)}))
            print(case, thr, "elliptical" if elliptical else "round", "run", restart, r.nit, "iterations", bool(r.success),
                  round(ev(x)["R_c"], 1), round(float(thr * np.exp(g(x))), 5), np.exp(x).round(1), flush=True)
            if feasible and (best is None or f(x) < best[0]):
                best = (f(x), x.copy(), True)
            if abs(previous - f(x)) < 1e-4:        # no further gain (SLSQP may also stop at its iteration limit there)
                break
            previous = f(x)
    row = dict(case=case, eta_min=thr, beams="elliptical" if elliptical else "round")
    if best is not None:
        x = best[1]
        for restart in range(3):                       # the same at full resolution, from the best point
            r = minimize(f, x, args=(True,), jac=df, method="SLSQP", bounds=[(lo, hi)] * len(x),
                         constraints=[dict(type="ineq", fun=g, jac=dg, args=(True,))],
                         options=dict(maxiter=25, ftol=1e-8))
            ok = g(r.x, True) > -1e-6
            runs.append(dict(case=case, thr=thr, elliptical=elliptical, restart=100 + restart, success=bool(r.success),
                             feasible=bool(ok), R_c=ev(r.x, True)["R_c"], eta_sym=thr * np.exp(g(r.x, True)),
                             **{f"x{i}_um": float(np.exp(v)) for i, v in enumerate(r.x)}))
            if not ok:
                break
            gain = f(x, True) - f(r.x, True) if g(x, True) > -1e-6 else np.inf
            x = np.clip(r.x, lo, hi)
            best = (f(x, True), x.copy(), bool(r.success) or gain < 1e-5)
            print(case, thr, "elliptical" if elliptical else "round", "full resolution", restart, r.nit, "iterations",
                  bool(r.success), round(ev(x, True)["R_c"], 1), np.exp(x).round(1), flush=True)
            if gain < 1e-5:
                break
        feasible_full = g(x, True) > -1e-6
        w = np.exp(x)
        if elliptical:
            row.update(w_p_along_um=w[0], w_s_along_um=w[1], w_i_along_um=w[2],
                       w_p_normal_um=w[3], w_s_normal_um=w[4], w_i_normal_um=w[5])
        else:
            row.update(w_p_along_um=w[0], w_s_along_um=w[1], w_i_along_um=w[2],
                       w_p_normal_um=w[0], w_s_normal_um=w[1], w_i_normal_um=w[2])
        full = ev(x, full=True)
        row.update({k: full[k] for k in ("R_c", "R_s", "R_i", "eta_s", "eta_i", "purity", "fwhm_s_nm", "fwhm_i_nm",
                                         "idler_shift_nm")})
        row.update(eta_sym=float(np.sqrt(full["eta_s"] * full["eta_i"])), converged=best[2] and bool(feasible_full),
                   at_bound=bool(np.any(np.isclose(x, lo, atol=1e-3) | np.isclose(x, hi, atol=1e-3))),
                   evaluations=len(cache))
    return row, runs


def jobs_for_paper():
    """Starting points: the brightest scan point at the threshold (round), and for elliptical beams the same with
    the waists normal to the walk-off replaced by those of the source without walk-off (and one round start)."""
    design = pd.read_csv(OUT / "focus_design_points.csv").set_index(["case", "eta_min"])
    start = lambda case, thr: np.log(design.loc[(case, thr), ["w_p_um", "w_s_um", "w_i_um"]].to_numpy(float))
    jobs = []
    for case in CASES:
        for thr in (0.8, 0.9, 0.95):
            s0 = start(case, thr)
            jobs.append(dict(case=case, thr=thr, elliptical=False, starts=[s0, s0 + np.log([0.8, 0.9, 0.9])]))
            if "nowalkoff" not in case:
                tight = start(case.split("_walkoff")[0] + "_nowalkoff", thr) if "L3mm" not in case \
                    else s0 + np.log(0.4)
                jobs.append(dict(case=case, thr=thr, elliptical=True,
                                 starts=[np.concatenate([s0, tight]), np.concatenate([s0, s0])]))
    return jobs


def jobs_for_figure():
    """More thresholds for the elliptical-beam curve of the KTP source in Fig. 6 (started from the solutions of
    results/focused/focus_optimum.csv at the neighbouring thresholds)."""
    done = pd.read_csv(OUT / "focus_optimum.csv")
    done = done[(done.case == "KTP_xz_walkoff") & (done.beams == "elliptical")].set_index("eta_min")
    cols = [f"w_{b}_{d}_um" for d in ("along", "normal") for b in ("p", "s", "i")]
    x = {t: np.log(done.loc[t, cols].to_numpy(float)) for t in done.index}
    plan = {0.6: [x[0.8] + np.log(0.6)], 0.7: [x[0.8] + np.log(0.8)], 0.85: [(x[0.8] + x[0.9]) / 2, x[0.9]],
            0.925: [(x[0.9] + x[0.95]) / 2, x[0.95]], 0.97: [x[0.95] + np.log(1.3)]}
    return [dict(case="KTP_xz_walkoff", thr=t, elliptical=True, starts=starts) for t, starts in plan.items()]


CURVE_THRESHOLDS = (0.70, 0.75, 0.80, 0.85, 0.875, 0.90, 0.925, 0.95, 0.96, 0.97)
CURVE_CASES = (("CTA_xy_walkoff", "round"), ("CTA_xy_nowalkoff", "round"), ("KTP_xz_walkoff", "round"),
               ("KTP_xz_walkoff", "elliptical"), ("KTP_xz_walkoff_L3mm", "round"))


def solved():
    """All optima computed so far (the three result files), one row per case, beams and threshold."""
    files = [OUT / f"{n}.csv" for n in ("focus_optimum", "focus_optimum_curve", "focus_optimum_curves")]
    return pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)


def jobs_for_curves():
    """The thresholds of the curves of the figure that are not solved yet, each started from the log-waists
    interpolated between the solved thresholds of the same case (and from that point with 10 % smaller waists)."""
    done, jobs = solved(), []
    for case, beams in CURVE_CASES:
        g = done[(done.case == case) & (done.beams == beams)].sort_values("eta_min")
        names = ("along", "normal") if beams == "elliptical" else ("along",)
        cols = [f"w_{b}_{d}_um" for d in names for b in ("p", "s", "i")]
        known = np.log(g[cols].to_numpy(float))
        for thr in CURVE_THRESHOLDS:
            if np.any(np.isclose(g.eta_min, thr)):
                continue
            x = np.array([np.interp(thr, g.eta_min, known[:, j]) for j in range(len(cols))])
            x += np.log(0.8) if thr < g.eta_min.min() else np.log(1.3) if thr > g.eta_min.max() else 0.0
            jobs.append(dict(case=case, thr=thr, elliptical=beams == "elliptical", starts=[x, x + np.log(0.9)]))
    return jobs


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"
    # python optimize.py          the rows of the table
    # python optimize.py figure   then: five more thresholds for the elliptical KTP curve
    # python optimize.py curves   then: the remaining thresholds of all curves of the figure
    jobs, stem = {"table": (jobs_for_paper, "focus_optimum"), "figure": (jobs_for_figure, "focus_optimum_curve"),
                  "curves": (jobs_for_curves, "focus_optimum_curves")}[mode]
    if mode == "curves":                         # solved() must not count the table that is rebuilt here
        (OUT / f"{stem}.csv").unlink(missing_ok=True)
    jobs = jobs()
    done = []
    with Pool(worker_count()) as pool:
        for result in pool.imap_unordered(optimum, jobs, chunksize=1):
            done.append(result)                      # written after every job, so that a stopped run keeps its part
            table = pd.DataFrame([d[0] for d in done]).sort_values(["case", "beams", "eta_min"])
            table.to_csv(OUT / f"{stem}.csv", index=False)
            pd.DataFrame([r for d in done for r in d[1]]).to_csv(OUT / f"{stem}_log.csv", index=False)
            print(result[0]["case"], result[0]["beams"], result[0]["eta_min"], "done", flush=True)
    print(table.round(4).to_string(index=False))
