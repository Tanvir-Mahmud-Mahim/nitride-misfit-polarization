"""What if the GaN under the Shen barriers was itself slightly compressed?

GaN grown on sapphire can keep a small in-plane compression after cooling, because sapphire shrinks
more than GaN. The barrier then grows coherently on a GaN lattice a_GaN (1 + e_s), e_s < 0, and the
mismatch it relieves by relaxing is smaller than the one computed from relaxed GaN:

    eps_c(e_s) = (a_GaN (1 + e_s) - a_barrier) / a_barrier.

The X-ray relaxation R of Shen et al. is measured against the GaN underneath, so R is unchanged, but
the misfit-line length per area L_A = 2 R eps_c / b and the piezoelectric change of the relaxed sample
both scale with eps_c. The constant polarization of the strained GaN, the same in every sample, is
absorbed by the fitted interface offset. This script repeats fit B of run_shen_uncertainty.py
(phi_B = 0.5 eV, errors in the relaxation of 0.05) for e_s = 0, -0.1, -0.125 and -0.2 percent, and gives the
crack share of run_crack_share.py that has the same effect on the mobility, 1 - eps_c(e_s) / eps_c(0).

Outputs results/gan_strain.json (with HSE=1, the hybrid-functional constants of Dreyer et al. 2016 and
e_s = 0 and -0.125 percent, results/gan_strain_hse.json).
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
T, PHI, R_SIGMA = 77.0, 0.5, 0.05


def fit(eps_c, gan, bar, x, y, theta0, lam_bulk):
    def f(theta, xx):
        ds = theta[0] * 1e12 * 1e4 * QE
        lam = theta[1] * QE * 1e9
        return np.array([S.model(t, T, PHI, gan, bar, eps_c, R=R, Lam=lam, dsig=ds)[0] / 1e12 for t, R in xx])
    model = labplan.Model("Shen 77 K, GaN strain test", f, ("dsig_1e12cm2", "Lambda_e_per_nm"), "run_gan_strain.py")
    A = labplan.fit(model, x, y, theta0)
    s = float(np.sqrt(((y - f(A.theta, x)) ** 2).sum() / (len(y) - 2)))
    B = labplan.fit_xy(model, x, y, A.theta, sigmas=s,
                       x_sigmas=np.array([[0.0, R_SIGMA if R > 0 else 0.0] for _, R in x]))
    p = labplan.propagate(lambda th: np.array([th[1] / lam_bulk]), B.theta, B.cov)
    return {"Lambda_e_per_nm": B.values["Lambda_e_per_nm"], "fraction_of_bare": float(np.ravel(p["value"])[0]),
            "sigma": float(np.ravel(p["sigma"])[0])}


def main():
    d = M.dft()
    hse = bool(os.environ.get("HSE"))
    if hse:     # hybrid-functional constants of Dreyer et al. (2016), as in run_shen_uncertainty.py hse
        dre = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
        d = {m: {"P_H": dre[m]["P_H"], "e31_proper": dre[m]["e31_proper"], "e33": dre[m]["e33"],
                 "C13_over_C33": d[m]["C13_over_C33"]} for m in ("AlN", "GaN")}
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    gan, bar, eps0 = S.setup(T, d)
    ts = data["thickness_nm"]
    ns = np.array(data["ns_77K_1e13cm2"]) * 10.0
    use = [i for i, t in enumerate(ts) if t != 75]
    x = np.array([[ts[i], S.R_RELAXED if ts[i] == S.T_RELAXED else 0.0] for i in use])
    y = ns[use]
    lam_bulk = -bar["P_H"] * bar["a"] * 1e-10 / QE * 1e-9
    U = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty_hse.json" if hse else "shen_uncertainty.json")))["phi"][str(PHI)]["fit_B"]
    theta0 = np.array([U["values"]["dsig_1e12cm2"], U["values"]["Lambda_e_per_nm"]])
    out = {"description": __doc__.split("\n\n")[0], "eps_c_relaxed_GaN": eps0, "cases": []}
    # the 0.6 GPa biaxial compression of MOCVD GaN on sapphire found by Kisielowski et al., Phys. Rev.
    # B 54, 17745 (1996), divided by the biaxial modulus C11 + C12 - 2 C13^2 / C33 (measured constants
    # of Polian et al. 1996), is a strain of about -0.125 percent
    M_biax = 390 + 145 - 2 * 106 ** 2 / 398
    out["kisielowski_strain"] = -0.6 / M_biax
    for es in ((0.0, -0.00125) if hse else (0.0, -0.001, -0.00125, -0.002)):
        eps_c = (gan["a"] * (1 + es) - bar["a"]) / bar["a"]
        r = fit(eps_c, gan, bar, x, y, theta0, lam_bulk)
        r.update({"e_s": es, "eps_c": eps_c, "equivalent_crack_share": 1 - eps_c / eps0,
                  "bare_ends_sigma_away": (1 - r["fraction_of_bare"]) / r["sigma"]})
        out["cases"].append(r)
        print(json.dumps(r), flush=True)
    # check: e_s = 0 reproduces fit B of run_shen_uncertainty.py
    out["check_e0_vs_uncertainty_fit"] = abs(out["cases"][0]["fraction_of_bare"] - U["fraction_of_bulk"])
    json.dump(out, open(os.path.join(ROOT, "results", "gan_strain_hse.json" if hse else "gan_strain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
