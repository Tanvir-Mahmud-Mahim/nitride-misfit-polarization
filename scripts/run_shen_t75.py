"""What the t = 75 nm sample of the Shen series says on its own.

Its relaxation was not measured, but it cannot exceed that of the thicker
t = 100 nm sample (R = 0.78 by X-ray), because the barriers differ only in
thickness and relaxation grows with thickness. For a line charge Lambda the
model needs some relaxation R75 to reproduce the measured 77 K density of
this sample. Requiring R75 <= R_max gives a lower limit on |Lambda| that does
not use the density of the t = 100 nm sample.

For each case (barrier mobility mu2 = 0 or 83 cm^2/Vs, PBEsol or HSE
constants, each surface barrier phi_B of the grid) the calibration on the
four strained samples is redone as in run_shen.py, and the |Lambda| at which
R75 = R_max is found, for R_max = 0.78 (measured) and 0.85 (upper end of the
sensitivity range), with the measured density as read and raised by the rms
scatter of the strained samples about the model (which lowers the loss and so
the limit). Outputs results/shen_t75_check.json.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE = 1.602176634e-19


def case(d, mu2, data, phi):
    T = 77.0
    gan, bar, eps_c = S.setup(T, d)
    ts = data["thickness_nm"]
    nH = np.array(data["ns_77K_1e13cm2"]) * 1e13
    muH = np.array(data["mu_77K_cm2Vs"])
    pseudo = [i for i, t in enumerate(ts) if t <= 65.0]

    def run(t, dsig, **kw):
        return S.model(t, T, phi, gan, bar, eps_c, dz=0.1, dsig=dsig, **kw)

    def logs(dsig):
        out = []
        for i in pseudo:
            n1, n2 = run(ts[i], dsig)
            n1x, _ = S.split(nH[i], muH[i], n2, mu2)
            out.append(np.log(n1 / n1x))
        return np.array(out)

    dsig = brentq(lambda x: logs(x).sum(), -0.03, 0.03, xtol=1e-6)
    rms = float(np.sqrt(np.mean(logs(dsig) ** 2)))
    i75 = ts.index(75)
    lam_bare = abs(S.limits(bar)[S.LIMITS[0]]) / QE * 1e-9
    res = {"phi_B_eV": phi, "dsig_Cm2": dsig, "rms": rms, "bare_e_per_nm": lam_bare, "lambda_min": {}}
    for Rmax in (0.78, 0.85):
        for tag, fac in (("as_read", 1.0), ("plus_rms", np.exp(rms))):
            def g(L):
                n1, n2 = run(75.0, dsig, R=Rmax, Lam=-L * QE * 1e9)
                n1x, _ = S.split(nH[i75] * fac, muH[i75], n2, mu2)
                return n1 - n1x
            # g(0) > 0 means neutral lines leave too many electrons even at R_max
            if g(0.0) <= 0:
                lm = 0.0
            else:
                lm = float(brentq(g, 0.0, 6.0, xtol=1e-3))
            res["lambda_min"]["R%.2f_%s" % (Rmax, tag)] = lm
    print(json.dumps(res), flush=True)
    return res


def main():
    d = M.dft()
    dre = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
    d_hse = {m: {"P_H": dre[m]["P_H"], "e31_proper": dre[m]["e31_proper"], "e33": dre[m]["e33"],
                 "C13_over_C33": d[m]["C13_over_C33"]} for m in ("AlN", "GaN")}
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    out = {"description": __doc__.split("\n\n")[0], "cases": []}
    for cname, dd in (("PBEsol", d), ("HSE", d_hse)):
        for mu2 in (0.0, 83.0):
            for phi in (0.5, 1.0, 1.5, 2.0):
                r = case(dd, mu2, data, phi)
                r.update({"constants": cname, "mu2": mu2})
                out["cases"].append(r)
                json.dump(out, open(os.path.join(ROOT, "results", "shen_t75_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
