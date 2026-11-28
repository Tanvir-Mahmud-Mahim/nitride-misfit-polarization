"""How well would a new thickness series fix the line charge? A plan made
with labplan (T. M. Mahim, https://github.com/TaN-MM-Org/labplan) before any
sample is grown.

The model is the 77 K model of the Shen series (run_shen.py, PBEsol
constants, phi_B = 0.5 eV, no parallel conduction), with the two fitted
numbers, the calibration sheet dsig and the line charge Lambda, at the values
of the joint fit (run_shen_uncertainty.py, fit A). Each planned sample is a
setting (barrier thickness t, relaxation R). Every density is given the
sample-to-sample scatter of the Shen series about the model; a relaxed
sample also carries the error of its measured relaxation, sigma_R, through
the slope dn/dR (effective-variance method, the first-order form of the
errors-in-settings fit). labplan.information then gives the error bar of
Lambda that the weighted fit of such data would report.

Check: the Shen design itself (four strained samples, one relaxed sample at
R = 0.78) must give back the error bar of the actual fit (0.53 e/nm with
sigma_R = 0.05). Planned designs: the four strained samples plus relaxed
samples of the same design (100 nm) at several relaxations, for sigma_R =
0.05 and 0.02, and for the largest design also with the scatter halved and
cut to a third. The relaxed samples of a real series would differ in
thickness as well; for the error of Lambda the relaxation is what matters.
Outputs results/plan_series.json.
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
T, PHI = 77.0, 0.5


def main():
    d = M.dft()
    gan, bar, eps_c = S.setup(T, d)
    unc = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"]["0.5"]
    theta = np.array([unc["fit_A"]["values"]["dsig_1e12cm2"], unc["fit_A"]["values"]["Lambda_e_per_nm"]])
    s = unc["fit_A"]["residual_sd_1e12"]

    def f(th, xx):
        ds = th[0] * 1e12 * 1e4 * QE
        lam = th[1] * QE * 1e9
        return np.array([S.model(t, T, PHI, gan, bar, eps_c, R=R, Lam=lam, dsig=ds)[0] / 1e12
                         for t, R in xx])
    model = labplan.Model("Shen 77 K model, phi_B = 0.5 eV", f, ("dsig_1e12cm2", "Lambda_e_per_nm"),
                          "scripts/run_shen.py of this work")
    slope = {}

    def dn_dR(t, R, h=0.01):
        key = (t, R)
        if key not in slope:
            slope[key] = float((f(theta, [[t, R + h]])[0] - f(theta, [[t, R - h]])[0]) / (2 * h))
        return slope[key]

    def plan(x, sR, fac=1.0):
        sig = np.array([np.hypot(fac * s, dn_dR(t, R) * sR) if R > 0 else fac * s for t, R in x])
        p = labplan.information(model, theta, np.array(x, float), sigmas=sig)
        return p["sigma"]["Lambda_e_per_nm"]

    strained = [[25.0, 0.0], [35.0, 0.0], [50.0, 0.0], [65.0, 0.0]]
    out = {"description": __doc__.split("\n\n")[0], "labplan_version": labplan.__version__,
           "scatter_1e12": s, "theta": theta.tolist(), "fit_B_sigma_Lambda": unc["fit_B"]["sigma"]["Lambda_e_per_nm"],
           "designs": []}
    designs = [("Shen design (check)", strained + [[100.0, 0.78]]),
               ("4 strained + 2 relaxed (R = 0.4, 0.8)", strained + [[100.0, 0.4], [100.0, 0.8]]),
               ("4 strained + 4 relaxed (R = 0.2 to 0.8)", strained + [[100.0, r] for r in (0.2, 0.4, 0.6, 0.8)]),
               ("4 strained + 8 relaxed (R = 0.2 to 0.8, twice)",
                strained + [[100.0, r] for r in (0.2, 0.4, 0.6, 0.8)] * 2),
               ("8 strained + 8 relaxed (all twice)",
                strained * 2 + [[100.0, r] for r in (0.2, 0.4, 0.6, 0.8)] * 2)]
    for name, x in designs:
        row = {"design": name, "settings": x}
        for sR in (0.05, 0.02):
            row["sigma_Lambda_sR_%.2f" % sR] = float(plan(x, sR))
        if name.startswith("8 strained"):
            for fac in (0.5, 1.0 / 3.0):
                row["sigma_Lambda_sR_0.02_scatter_x%.2f" % fac] = float(plan(x, 0.02, fac))
        print(json.dumps(row), flush=True)
        out["designs"].append(row)
    out["dn_dR_1e12_per_unit_R"] = {"%g,%g" % k: v for k, v in slope.items()}
    json.dump(out, open(os.path.join(ROOT, "results", "plan_series.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
