"""Lines made of separate charges: an upper limit on the extra scattering.

The mobility limits treat the charge of each line as smooth along its length. If the charge is made of
electrons trapped on core sites, the number of electrons on a stretch of line can vary from stretch to
stretch, and these variations scatter as extra point charges. This script computes the largest such
effect, for sites that are filled at random and independently, and compares it with the scattering of
the smooth line.

Model. Sites one core period s apart along each line (s = a 3^{1/2} = 0.55 nm for lines along
<1-100>, as for the a + c lines; s = a = 0.32 nm for lines along <11-20>), each holding at most one
electron. A line of charge Lambda per length fills a fraction p = |Lambda| s of its sites. Random filling
gives charge variations with variance p (1 - p) e^2 per site, which scatter like point charges at the
interface with areal density N = L_A p (1 - p) / s; the mean charge is the smooth line already treated.
Each point charge is weak (a few meV at the electrons), so the Born approximation is used, with the
Fang-Howard form factor and Thomas-Fermi screening of the electron sheet as in the other scripts:

    U(q) = e^2 F(q) / (2 eps q (1 + G(q) D e^2 / (2 eps q))),
    1 / tau = N m / (2 pi hbar^3) int_0^{2 pi} |U(2 k_F sin(theta / 2))|^2 (1 - cos theta) d theta.

Random filling is the worst case. Electrons on neighbouring sites repel strongly (about 0.25 eV at
0.55 nm in GaN, against k T = 6.6 meV at 77 K), which orders them along the line and removes the slow
variations that scatter; the bound charge of the cores does not vary at all. So the true effect lies
between zero and the value computed here.

Check: for charges far from a strongly screening sheet the same integral gives the closed form
mu = 8 e (k_F d)^3 / (pi hbar N) of remote impurities.

Outputs results/line_discrete.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from nmp import lines  # noqa: E402
from nmp import materials as M  # noqa: E402
import run_line_nonlinear as NL  # noqa: E402
import run_shen as S  # noqa: E402

ROOT = os.path.join(HERE, "..")
HBAR, M0, QE, EPS0 = NL.HBAR, NL.M0, NL.QE, NL.EPS0


def point_rate(N, n_s, m_rel, eps_r, nth=4000):
    """Born transport rate (1/s) of random point charges e at the interface, areal density N."""
    m = m_rel * M0
    eps = eps_r * EPS0
    kF = np.sqrt(2 * np.pi * n_s)
    th = (np.arange(nth) + 0.5) * 2 * np.pi / nth
    q = 2 * kF * np.sin(th / 2)
    F, G = NL.form_factors(q, n_s, m_rel, eps_r)
    D = m / (np.pi * HBAR ** 2)
    U = QE ** 2 * F / (2 * eps * q * (1 + G * D * QE ** 2 / (2 * eps * q)))
    return N * m / (2 * np.pi * HBAR ** 3) * np.sum(U ** 2 * (1 - np.cos(th))) * (2 * np.pi / nth)


def main():
    d = M.dft()
    gan77, bar, eps_c = S.setup(77.0, d)
    m_rel, eps_r = gan77["me"], gan77["eps"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    mob = sh["mobility"]
    n_s = mob["n2DEG_relaxed"] * 1e4
    L_A = sh["L_A_per_cm"] * 100.0
    a = M.algan(0.0, 77.0, d)["a"] * 1e-10
    m = m_rel * M0
    out = {"description": __doc__.split("\n\n")[0], "n_s_cm2": n_s / 1e4, "L_A_per_cm": L_A / 100}

    # check: for charges far from a strongly screening sheet (form factor e^{-q d}, k_F d >> 1, q << q_TF)
    # the rate has the closed form mu = 8 e (k_F d)^3 / (pi hbar N) of remote impurities
    kF = np.sqrt(2 * np.pi * n_s)
    dd, N0 = 40e-9, 1e15
    th = (np.arange(200000) + 0.5) * 2 * np.pi / 200000
    q = 2 * kF * np.sin(th / 2)
    U = (np.pi * HBAR ** 2 / m) * np.exp(-q * dd)
    r = N0 * m / (2 * np.pi * HBAR ** 3) * np.sum(U ** 2 * (1 - np.cos(th))) * (2 * np.pi / len(th))
    out["check_remote_limit"] = (QE / (m * r)) / (8 * QE * (kF * dd) ** 3 / (np.pi * HBAR * N0)) - 1
    out["cases"] = []
    for s_label, s in (("lines along <1-100>, s = 0.55 nm", np.sqrt(3) * a), ("lines along <11-20>, s = 0.32 nm", a)):
        rows = []
        for lam_e in (0.3, 0.5, 0.84, 1.0, 1.17, 1.5):
            p = min(lam_e * 1e9 * s, 1.0)
            N = L_A * p * (1 - p) / s
            r = point_rate(N, n_s, m_rel, eps_r)
            mu = QE / (m * r) * 1e4 if r > 0 else float("inf")
            rows.append({"Lambda_e_per_nm": lam_e, "filled_fraction": p, "N_cm2": N / 1e4,
                         "mobility_random_filling_cm2Vs": mu})
        out["cases"].append({"sites": s_label, "s_nm": s * 1e9, "rows": rows})
    # effect on the mobility estimate of the line charge: add the worst-case extra scattering (sites
    # 0.32 nm apart, random filling) to the smooth-line scattering of results/line_aniso.json
    pa = os.path.join(ROOT, "results", "line_aniso.json")
    if os.path.exists(pa):
        AN = json.load(open(pa))
        mu, refs = AN["mu_cm2Vs"], AN["mu_ref_cm2Vs"]
        worst = out["cases"][1]["rows"]
        lw = np.array([r["Lambda_e_per_nm"] for r in worst])
        iw = np.array([1 / r["mobility_random_filling_cm2Vs"] for r in worst])
        shifts = []
        for c in AN["shen_77K"]:
            if c["edge_fraction_sin_t"] != 1.0:                 # same line density as assumed here
                continue
            fa = np.array([r["fraction_of_bare"] for r in c["rows"]])
            lam = np.array([r["Lambda_abs_e_per_nm"] for r in c["rows"]])
            inv = np.array([1 / r["mobility_lines_cm2Vs"] for r in c["rows"]])
            inv_tot = inv + np.interp(lam, lw, iw, left=0.0)
            for mr, f0 in zip(refs, c["fraction_estimate"]):
                t = 1 / mu - 1 / mr
                for i in range(1, len(fa)):
                    if (inv_tot[i - 1] - t) * (inv_tot[i] - t) <= 0:
                        f1 = fa[i - 1] + (t - inv_tot[i - 1]) * (fa[i] - fa[i - 1]) / (inv_tot[i] - inv_tot[i - 1])
                        shifts.append(float(f0 - f1))
                        break
        out["estimate_shift_fraction_of_bare_max"] = max(shifts)
        out["estimate_shift_fraction_of_bare_min"] = min(shifts)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "line_discrete.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
