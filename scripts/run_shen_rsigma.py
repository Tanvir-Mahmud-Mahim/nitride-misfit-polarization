"""How much the error bar of the line charge depends on the assumed error of
the measured relaxation (Shen series, 77 K, phi_B = 0.5 eV).

run_shen_uncertainty.py gives the relaxation R = 0.78 of the relaxed sample an
error bar of 0.05 (fit B). Shen et al. give no error for R. This script
repeats fit B with error bars of 0, 0.05 (as in the paper, a check that the
stored result is reproduced) and 0.10, with the PBEsol and the HSE constants.
Outputs results/shen_rsigma_check.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import labplan  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE = 1.602176634e-19
T = 77.0
PHI = 0.5


def run(hse):
    d = M.dft()
    if hse:
        dre = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
        d = {m: {"P_H": dre[m]["P_H"], "e31_proper": dre[m]["e31_proper"], "e33": dre[m]["e33"],
                 "C13_over_C33": d[m]["C13_over_C33"]} for m in ("AlN", "GaN")}
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    gan, bar, eps_c = S.setup(T, d)
    ts = data["thickness_nm"]
    ns = np.array(data["ns_77K_1e13cm2"]) * 10.0
    use = [i for i, t in enumerate(ts) if t != 75]
    x = np.array([[ts[i], S.R_RELAXED if ts[i] == S.T_RELAXED else 0.0] for i in use])
    y = ns[use]
    lam_bulk = -bar["P_H"] * bar["a"] * 1e-10 / QE * 1e-9

    def f(theta, xx):
        ds = theta[0] * 1e12 * 1e4 * QE
        lam = theta[1] * QE * 1e9
        return np.array([S.model(t, T, PHI, gan, bar, eps_c, R=R, Lam=lam, dsig=ds)[0] / 1e12
                         for t, R in xx])
    model = labplan.Model("Shen 77 K, phi_B = 0.5 eV", f, ("dsig_1e12cm2", "Lambda_e_per_nm"),
                          "scripts/run_shen.py of this work")
    stored = json.load(open(os.path.join(ROOT, "results",
                                         "shen_uncertainty_hse.json" if hse else "shen_uncertainty.json")))
    A0 = stored["phi"]["0.5"]["fit_A"]["values"]
    A = labplan.fit(model, x, y, np.array([A0["dsig_1e12cm2"], A0["Lambda_e_per_nm"]]))
    s = float(np.sqrt(((y - f(A.theta, x)) ** 2).sum() / (len(y) - 2)))
    rows = {}
    for rs in (0.0, 0.05, 0.10):
        B = labplan.fit_xy(model, x, y, A.theta, sigmas=s,
                           x_sigmas=np.array([[0.0, rs if R > 0 else 0.0] for _, R in x]))
        p = labplan.propagate(lambda th: np.array([th[1] / lam_bulk]), B.theta, B.cov)
        rows["%.2f" % rs] = {"Lambda_e_per_nm": B.values["Lambda_e_per_nm"],
                             "Lambda_sigma": B.sigma["Lambda_e_per_nm"],
                             "fraction_of_bulk": float(np.ravel(p["value"])[0]),
                             "fraction_sigma": float(np.ravel(p["sigma"])[0])}
        print("hse" if hse else "pbesol", rs, json.dumps(rows["%.2f" % rs]), flush=True)
    return {"stored_fit_B": stored["phi"]["0.5"]["fit_B"]["sigma"], "rows": rows}


def main():
    out = {"description": __doc__.split("\n\n")[0], "labplan_version": labplan.__version__,
           "PBEsol": run(False), "HSE": run(True)}
    json.dump(out, open(os.path.join(ROOT, "results", "shen_rsigma_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
