"""Does the strain of the GaN under the Shen barriers change the estimate? No, because of how the
relaxation was measured.

GaN grown on sapphire can keep a small in-plane compression e_s after cooling. The barrier then grows
coherently on a GaN lattice a_G = a0_G (1 + e_s), and its coherent strain is

    eps_c(e_s) = (a0_G (1 + e_s) - a0_B) / a0_B.

Shen et al. define the relaxation from the MEASURED in-plane lattice constants of both layers, a_B and
a_G, and the strain-free ones, a0_B and a0_G (Appl. Phys. Lett. 76, 2746 (2000), text below Fig. 4):

    R = (a_B - a_G) / (a0_B - a0_G).

The misfit the dislocations take up is a_G - a_B = R (a0_G - a0_B), so the line length per area,
L_A = 2 R |eps_c(0)| / b, and the change of the barrier strain on relaxation, -R eps_c(0), do not depend
on e_s. What e_s does change, the coherent strain of every barrier and the polarization of the strained
GaN, is the same in all samples and is absorbed by the fitted interface offset. In the model this is a
relaxation R' = R eps_c(0) / eps_c(e_s) counted from the coherent strain eps_c(e_s).

The script repeats fit B of run_shen_uncertainty.py (phi_B = 0.5 eV, errors in the relaxation of 0.05)
with this definition for e_s = 0, -0.125 and -0.2 percent (the estimate must not move), and, to show
what the definition protects against, once with R counted from the mismatch to the compressed GaN
(R' = R), as version 1.24.0 assumed. -0.125 percent is the 0.6 GPa biaxial compression that Kisielowski
et al., Phys. Rev. B 54, 17745 (1996), found in MOCVD GaN on sapphire, divided by the biaxial modulus.

Outputs results/gan_strain.json.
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


def fit(eps_c, gan, bar, x, y, theta0, lam_bulk, scale=1.0):
    """Fit B with the relaxation R of the data counted as R' = scale * R from the coherent strain eps_c."""
    def f(theta, xx):
        ds = theta[0] * 1e12 * 1e4 * QE
        lam = theta[1] * QE * 1e9
        return np.array([S.model(t, T, PHI, gan, bar, eps_c, R=scale * R, Lam=lam, dsig=ds)[0] / 1e12
                         for t, R in xx])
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
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    gan, bar, eps0 = S.setup(T, d)
    ts = data["thickness_nm"]
    ns = np.array(data["ns_77K_1e13cm2"]) * 10.0
    use = [i for i, t in enumerate(ts) if t != 75]
    x = np.array([[ts[i], S.R_RELAXED if ts[i] == S.T_RELAXED else 0.0] for i in use])
    y = ns[use]
    lam_bulk = -bar["P_H"] * bar["a"] * 1e-10 / QE * 1e-9
    U = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"][str(PHI)]["fit_B"]
    theta0 = np.array([U["values"]["dsig_1e12cm2"], U["values"]["Lambda_e_per_nm"]])
    out = {"description": __doc__.split("\n\n")[0], "eps_c_relaxed_GaN": eps0, "cases": []}
    # the 0.6 GPa biaxial compression of MOCVD GaN on sapphire found by Kisielowski et al., Phys. Rev.
    # B 54, 17745 (1996), divided by the biaxial modulus C11 + C12 - 2 C13^2 / C33 (measured constants
    # of Polian et al. 1996), is a strain of about -0.125 percent
    M_biax = 390 + 145 - 2 * 106 ** 2 / 398
    out["kisielowski_strain"] = -0.6 / M_biax
    cases = [(0.0, "Shen definition"), (-0.00125, "Shen definition"), (-0.002, "Shen definition"),
             (-0.00125, "counted from the mismatch to the compressed GaN (not what Shen et al. measured)")]
    for es, how in cases:
        eps_c = (gan["a"] * (1 + es) - bar["a"]) / bar["a"]
        scale = eps0 / eps_c if how == "Shen definition" else 1.0
        r = fit(eps_c, gan, bar, x, y, theta0, lam_bulk, scale=scale)
        r.update({"e_s": es, "definition": how, "eps_c": eps_c, "R_scale": scale,
                  "bare_ends_sigma_away": (1 - r["fraction_of_bare"]) / r["sigma"]})
        out["cases"].append(r)
        print(json.dumps(r), flush=True)
    shen = [c for c in out["cases"] if c["definition"] == "Shen definition"]
    out["max_change_of_fraction_with_shen_definition"] = max(abs(c["fraction_of_bare"] - shen[0]["fraction_of_bare"])
                                                             for c in shen)
    # check: e_s = 0 reproduces fit B of run_shen_uncertainty.py
    out["check_e0_vs_uncertainty_fit"] = abs(out["cases"][0]["fraction_of_bare"] - U["fraction_of_bulk"])
    json.dump(out, open(os.path.join(ROOT, "results", "gan_strain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
