"""How likely is a planned series to rule out bare ends, or neutral lines? A plan made with
labplan (T. M. Mahim, https://github.com/TaN-MM-Org/labplan, version 0.8.0 or later).

Same model, errors and designs as scripts/run_plan_series.py. The data are assumed to follow the
Shen estimate (the joint fit, fit A). The fitted model is the same Schroedinger-Poisson model with
the line charge held at the bare-end value, or at zero (neutral lines), and only the calibration
sheet charge free. The chance that the chi-squared test of that fit rejects it at the 1 percent
level follows from the noncentral chi-squared distribution (labplan.discriminate), with the
noncentrality found by a direct one-parameter minimisation; labplan.rejection_chance (its own fit)
and SciPy's ncx2 are run alongside as cross-checks.

Outputs results/plan_rejection.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import labplan  # noqa: E402
from labplan.discriminate import chi2_upper_quantile, noncentral_chi2_tail  # noqa: E402
from scipy.stats import chi2 as chi2_dist, ncx2  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE = 1.602176634e-19
T, PHI = 77.0, 0.5


def main():
    d = M.dft()
    gan, bar, eps_c = S.setup(T, d)
    unc = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"]["0.5"]
    theta = np.array([unc["fit_A"]["values"]["dsig_1e12cm2"], unc["fit_A"]["values"]["Lambda_e_per_nm"]])
    s = unc["fit_A"]["residual_sd_1e12"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    lam_bare = sh["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"]
    cache = {}

    def n_of(ds, lam, t, R):
        key = (round(ds, 6), round(lam, 6), t, R)
        if key not in cache:
            cache[key] = S.model(t, T, PHI, gan, bar, eps_c, R=R, Lam=lam * QE * 1e9,
                                 dsig=ds * 1e12 * 1e4 * QE)[0] / 1e12
        return cache[key]

    def f2(th, xx):
        return np.array([n_of(th[0], th[1], t, R) for t, R in xx])
    true = labplan.Model("Shen 77 K model", f2, ("dsig_1e12cm2", "Lambda_e_per_nm"), "run_shen.py")

    def fixed(lam):
        return labplan.Model("Lambda = %.3f" % lam, lambda th, xx: f2([th[0], lam], xx),
                             ("dsig_1e12cm2",), "run_shen.py")

    def slope(t, R, h=0.01):
        return float((f2(theta, [[t, R + h]])[0] - f2(theta, [[t, R - h]])[0]) / (2 * h))

    strained = [[25.0, 0.0], [35.0, 0.0], [50.0, 0.0], [65.0, 0.0]]
    relaxed4 = [[100.0, r] for r in (0.2, 0.4, 0.6, 0.8)]
    designs = [("Shen design", strained + [[100.0, 0.78]], 1.0),
               ("4 strained + 4 relaxed", strained + relaxed4, 1.0),
               ("8 strained + 8 relaxed", strained * 2 + relaxed4 * 2, 1.0),
               ("8 strained + 8 relaxed, half the scatter", strained * 2 + relaxed4 * 2, 0.5)]
    out = {"description": __doc__.split("\n\n")[0], "labplan_version": labplan.__version__,
           "theta_true": theta.tolist(), "Lambda_bare_e_per_nm": lam_bare, "scatter_1e12": s,
           "level": 0.01, "rows": []}
    for name, x, fac in designs:
        for sR in (0.05, 0.02):
            sig = np.array([np.hypot(fac * s, slope(t, R) * sR) if R > 0 else fac * s for t, R in x])
            row = {"design": name, "sigma_R": sR}
            y0 = f2(theta, x)
            dof = len(x) - 1
            thr = chi2_upper_quantile(0.01, dof)
            for lab, lam in (("bare ends", lam_bare), ("neutral", 0.0)):
                # noncentrality: chi-squared of the fixed-Lambda model fitted to the noise-free readings,
                # by a direct one-parameter minimisation (golden section on the calibration charge)
                def chi2(ds):
                    return float(np.sum(((f2([ds, lam], x) - y0) / sig) ** 2))
                a_, b_ = theta[0] - 30.0, theta[0] + 30.0
                g = (np.sqrt(5) - 1) / 2
                c_, d_ = b_ - g * (b_ - a_), a_ + g * (b_ - a_)
                while b_ - a_ > 1e-4:
                    if chi2(c_) < chi2(d_):
                        b_ = d_
                    else:
                        a_ = c_
                    c_, d_ = b_ - g * (b_ - a_), a_ + g * (b_ - a_)
                ds_best = 0.5 * (a_ + b_)
                lam_nc = chi2(ds_best)
                chance = noncentral_chi2_tail(thr, dof, lam_nc)[0]
                entry = {"chance": float(chance), "noncentrality": lam_nc, "dsig_best_1e12": ds_best,
                         "chance_scipy": float(ncx2.sf(thr, dof, lam_nc)) if lam_nc > 0 else None,
                         "threshold_scipy": float(chi2_dist.isf(0.01, dof)), "threshold": float(thr)}
                try:   # labplan's own fit, where it converges, as a cross-check
                    r = labplan.rejection_chance(true, theta, fixed(lam), [ds_best], np.array(x, float), sig,
                                                 level=0.01)
                    entry["labplan_noncentrality"] = float(r["noncentrality"])
                    entry["labplan_chance"] = float(r["chance"])
                except RuntimeError as e:
                    entry["labplan_noncentrality"] = None
                    entry["labplan_note"] = str(e)[:80]
                row[lab] = entry
            print(json.dumps(row), flush=True)
            out["rows"].append(row)
    json.dump(out, open(os.path.join(ROOT, "results", "plan_rejection.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
