"""Does the Hall effect give the true electron density of the relaxed Shen sample?

The density estimate uses the Hall densities of Shen et al. as the electron densities. A Hall
measurement returns n_H = n / r_H, and r_H = 1 only if every electron relaxes its momentum in the
same way. Three things could make r_H differ from 1 in these samples:

(1) Misfit lines scatter anisotropically. A straight line reflects an electron like a mirror,
    reversing only the momentum normal to the line, so electrons moving along a line family are not
    scattered by it. The linearized Boltzmann equation is solved on the Fermi circle, as in
    run_line_network_check.py, but with a weak magnetic field (rotation term w d/dphi) and with the
    lines in the strongest case, full reflection (bare ends and the estimated charge both saturate,
    run_line_exact.py): a family of normal theta and length per area n_L scatters an electron at phi
    at the rate n_L v |cos(phi - theta)| to its mirror state. Other scattering is isotropic, at the
    strength the strained samples show. Line arrangements: three equal families at 60 degrees, three
    unequal ones, two, and one. r_H follows from the resistivity tensor, r_H = |rho_xy| / w in units in
    which an isotropic relaxation time gives exactly 1 (checked).
(2) The rates depend on energy (full reflection grows with the speed), and the 77 K Fermi
    distribution has a width: r_H = <tau^2><1> / <tau>^2 with the weight E (-df/dE) of a 2D gas.
(3) A second subband. If some electrons sit in a second subband with a different mobility, a single
    field Hall measurement returns (n1 mu1 + n2 mu2)^2 / (n1 mu1^2 + n2 mu2^2), less than n1 + n2.
    The occupations come from the model of run_shen.py at each measured density (as in
    run_mobility_floor.py); mobility ratios mu2 / mu1 from 0.3 to 1 bracket the unknown.

The resulting bias of the relaxed density, relative to the strained densities that calibrate the
model, is turned into a shift of the line charge with Lambda L_A = e * (change of the loss of
electrons), L_A of the relaxed sample.

Outputs results/hall_check.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_mobility_floor as MF  # noqa: E402
import run_shen as RS  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE, HBAR, M0, KB = 1.602176634e-19, 1.054571817e-34, 9.1093837e-31, 1.380649e-23
T = 77.0
GREF = 8 / (3 * np.pi)       # transport rate of fully reflecting random lines, units v L_A = 1


def tensor(fams, gbg, w, N=720):
    """Conductivity tensor (units: an isotropic relaxation time tau gives tau) on the Fermi circle."""
    d = 2 * np.pi / N
    phi = (np.arange(N) + 0.5) * d
    A = np.zeros((N, N))
    idx = np.arange(N)
    for th, nL in fams:
        G = nL * np.abs(np.cos(phi - th))
        k = int(round((2 * th + np.pi) / d))
        A[idx, idx] += G
        A[idx, (k - idx - 1) % N] -= G                       # mirror state 2 theta + pi - phi
    A += gbg * (np.eye(N) - 1.0 / N)                         # isotropic other scattering
    D = (np.roll(np.eye(N), 1, axis=1) - np.roll(np.eye(N), -1, axis=1)) / (2 * d)
    Mx = A + w * D + 1e-10 * np.eye(N)
    S = np.zeros((2, 2))
    for a, al in enumerate((0.0, np.pi / 2)):
        chi = np.linalg.solve(Mx, np.cos(phi - al))
        S[0, a], S[1, a] = 2 * np.mean(chi * np.cos(phi)), 2 * np.mean(chi * np.sin(phi))
    return S


def hall_factor(fams, gbg, w=1e-4):
    rho = np.linalg.inv(tensor(fams, gbg, w))
    return abs(rho[1, 0] - rho[0, 1]) / 2 / w


def thermal_factor(EF_eV, frac_lines):
    """r_H from the energy spread: lines (full reflection, rate ~ sqrt(E)) plus constant other rate."""
    kT = KB * T / QE
    E = np.linspace(max(1e-4, EF_eV - 40 * kT), EF_eV + 40 * kT, 20001)
    x = (E - EF_eV) / kT
    wgt = E * np.exp(x) / (1 + np.exp(x)) ** 2
    rate = frac_lines * np.sqrt(E / EF_eV) + (1 - frac_lines)
    tau = 1 / rate
    return np.trapezoid(wgt * tau ** 2, E) * np.trapezoid(wgt, E) / np.trapezoid(wgt * tau, E) ** 2


def main():
    lines_hi = json.load(open(os.path.join(ROOT, "results", "mobility_floor.json")))["bare_lines_alone_cm2Vs"][1]
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    mu_str = np.mean([m for t, m in zip(data["thickness_nm"], data["mu_77K_cm2Vs"]) if t <= 65])
    bg = lines_hi / mu_str                                   # other scattering relative to the lines
    out = {"description": __doc__.split("\n\n")[0], "T_K": T, "other_over_lines": bg}
    out["check_isotropic"] = hall_factor([], 1.0)
    arr = {"three equal families": [(0, 1 / 3), (np.pi / 3, 1 / 3), (2 * np.pi / 3, 1 / 3)],
           "three families 2:1:1": [(0, 0.5), (np.pi / 3, 0.25), (2 * np.pi / 3, 0.25)],
           "two families": [(0, 0.5), (np.pi / 3, 0.5)],
           "one family": [(0, 1.0)]}
    out["anisotropy"] = {}
    for lab, fams in arr.items():
        out["anisotropy"][lab] = {"with_other_scattering": hall_factor(fams, GREF * bg),
                                  "lines_only": hall_factor(fams, GREF * 1e-3)}
        print(lab, out["anisotropy"][lab], flush=True)
    # (2) energy spread, (3) second subband, from the model at the measured densities
    d = M.dft()
    gan, bar, eps_c = RS.setup(T, d)
    S = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    sub = {}
    for t, n in zip(data["thickness_nm"], data["ns_77K_1e13cm2"]):
        if t == 75:
            continue
        st, r, x = MF.solve(t, S["phi_B_eV"], S["dsig_Cm2"], gan, bar, eps_c, n * 1e17)
        sel, w, v2, g = st._subbands(r["Ec"], st.me)
        kT = KB * T / QE
        occ = g * kT * np.logaddexp(0.0, -w / kT)            # m^-2 per subband (E_F = 0)
        n1, n2 = occ[0], occ[1:].sum()
        EF = -w[0]
        rec = {"ns_1e13cm2": n, "E_F_above_first_eV": float(EF), "second_subband_share": float(n2 / (n1 + n2))}
        for ratio in (0.3, 0.5, 1.0):
            nh = (n1 + ratio * n2) ** 2 / (n1 + ratio ** 2 * n2)
            rec["hall_over_true_mu2_over_mu1_%g" % ratio] = float(nh / (n1 + n2))
        sub[str(t)] = rec
        print(t, rec, flush=True)
    out["subbands"] = sub
    rel = sub["100"]
    out["thermal_factor_relaxed"] = float(thermal_factor(rel["E_F_above_first_eV"], 1 / (1 + bg)))
    # shift of Lambda: true densities n_H / bias; strained ones set the calibration (coherent value)
    SA = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    n_coh = SA["coherent_t100"]["n2DEG_model"] * 1e4      # m^-2
    n_rel = rel["ns_1e13cm2"] * 1e17
    LA = SA["L_A_per_cm"] * 100
    lam_bare = bar["P_H"] * bar["a"] * 1e-10 / QE * 1e-9     # e/nm, bare-end charge of the barrier
    shifts = []
    rh_min = min(min(v.values()) for v in out["anisotropy"].values() if v)
    rh_set = [out["anisotropy"]["three equal families"]["with_other_scattering"],
              out["anisotropy"]["two families"]["with_other_scattering"], out["thermal_factor_relaxed"]]
    for ratio in (0.3, 0.5, 1.0):
        k = "hall_over_true_mu2_over_mu1_%g" % ratio
        b_str = np.mean([s[k] for t, s in sub.items() if float(t) <= 65])
        b_rel = rel[k]
        for rh in rh_set + [1.0]:
            n_rel_true = n_rel / b_rel * rh                  # n_H = n / r_H
            n_coh_true = n_coh / b_str
            d_loss = (n_coh_true - n_rel_true) - (n_coh - n_rel)
            shifts.append(d_loss / LA * 1e-9 / lam_bare)        # fraction of the bare-end charge
    out["fraction_shift_range"] = [float(min(shifts)), float(max(shifts))]
    out["hall_factor_range"] = [float(min(rh_set)), float(max(rh_set))]
    out["hall_factor_min_any_arrangement"] = float(rh_min)
    print(json.dumps({k: out[k] for k in ("fraction_shift_range", "hall_factor_range", "thermal_factor_relaxed",
                                          "hall_factor_min_any_arrangement", "check_isotropic")}))
    json.dump(out, open(os.path.join(ROOT, "results", "hall_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
