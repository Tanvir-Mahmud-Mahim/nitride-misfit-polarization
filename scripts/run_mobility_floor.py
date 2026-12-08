"""Scattering the relaxed Shen sample cannot avoid, and what it leaves for bare-end lines.

Bare-end lines alone hold the 77 K mobility of the relaxed Shen sample to 530 to 1070 cm^2/Vs
(run_line_aniso.py), at or just below the 1108 measured, so they leave almost no room for any
other scattering. The other scattering of the relaxed sample is not measured. This script
computes a lower limit to it from mechanisms that the relaxed sample must have, because its
barrier and GaN are grown like those of the strained samples:

  (1) the ionized donors of the doped barrier that are not screened by the barrier's own free
      electrons (the net positive charge between the 3 nm spacer and the undepleted part),
  (2) acoustic lattice vibrations (deformation potential only, the smaller published value),
  (3) optionally alloy disorder in the barrier and ionized background donors of the GaN.

Method. For each Shen sample the model of run_shen.py (77 K, the fitted surface barrier and
interface offset) is solved with an extra interface charge chosen so that it reproduces the
measured 2DEG density. The electron profile |psi|^2 = n(z) / n_s of the quantum electrons and the
net ionized donor profile are taken from that solution. Momentum relaxation rates of a degenerate
2DEG (k_F from n_s, one spin-degenerate band):

  remote / background donors:  1/tau = m / (2 pi hbar^3) Int_0^2pi dtheta (1 - cos theta)
                               Int dz N(z) |u_q(z)|^2,  q = 2 k_F sin(theta/2),
                               u_q(z) = e^2 F(q, z) / (2 eps q eps_s(q)),
                               F(q, z) = Int |psi(z')|^2 exp(-q |z - z'|) dz',
                               eps_s(q) = 1 + (q_TF / q) G(q), q_TF = m e^2 / (2 pi eps hbar^2),
                               G(q) = Int Int |psi|^2 |psi'|^2 exp(-q |z - z'|)
  acoustic (deformation):      1/tau = m Xi^2 k T / (hbar^3 rho v_L^2) Int psi^4 dz
  alloy disorder:              1/tau = m Omega x (1 - x) U^2 / hbar^3 Int_barrier psi^4 dz,
                               Omega = sqrt(3) a^2 c / 4 per cation

(Davies, The Physics of Low-Dimensional Semiconductors, Ch. 8-9; Ando, Fowler and Stern,
Rev. Mod. Phys. 54, 437 (1982); the alloy formula as used for AlGaN/GaN by Jena et al.).

Check. The same floor computed for the four strained samples must not exceed their measured
scattering (mobility of 2711 to 3019 cm^2/Vs); otherwise the parameters would be too large.

Result: results/mobility_floor.json.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_shen as RS  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE, HBAR, M0, EPS0, KB = 1.602176634e-19, 1.054571817e-34, 9.1093837e-31, 8.8541878128e-12, 1.380649e-23
T = 77.0
XI_DP = (8.3, 9.1)          # eV, GaN conduction-band deformation potential (low and typical values)
RHO, V_L = 6150.0, 6560.0   # kg/m^3, m/s (GaN)
U_ALLOY = (0.5, 1.0)        # eV, alloy scattering potential (cautious range; 1.8 eV is often used)
LAMBDA_IR = (0.5, 1.0, 2.0, 3.0, 5.0)   # nm, lateral correlation length of interface roughness
N_GAN_BG = 4.47e16          # cm^-3, carrier density of the undoped GaN at 300 K (Shen et al.)


def solve(t, phi_B, dsig, gan, bar, eps_c, n_target):
    """Model solution of sample t with an extra interface charge giving n_target (m^-2)."""
    def run(x):
        st = RS.structure(t, T, phi_B, gan, bar, eps_c, dz=0.1, dsig=dsig + x)
        r = st.solve()
        return st, r

    def f(x):
        st, r = run(x)
        return RS.two_deg(st, r)[0] * 1e4 - n_target
    x = brentq(f, -0.08, 0.04, xtol=1e-7)
    return run(x) + (x,)


def rates(st, r, gan, bar, n_s, gan_bg=0.0):
    z = st.z * 1e-9
    dz = st.dz * 1e-9
    zi = RS.GAN_T * 1e-9                                    # interface position
    rho = r["n_quantum"] / (r["n_quantum"].sum() * dz)        # |psi|^2 (m^-1), density weighted
    m = gan["me"] * M0
    eps = gan["eps"] * EPS0
    kF = np.sqrt(2 * np.pi * n_s)
    qTF = m * QE ** 2 / (2 * np.pi * eps * HBAR ** 2)
    keep = rho > rho.max() * 1e-9
    zq, pq = z[keep], rho[keep]
    # ionized donors not compensated by free electrons (barrier), m^-3
    net = np.clip(r["Nd_ionized"] - r["n_classical"], 0.0, None)
    net[z <= zi + 1e-12] = 0.0
    bg = np.where(z < zi, gan_bg * 1e6, 0.0) if gan_bg else np.zeros_like(z)
    th = np.linspace(1e-4, 2 * np.pi - 1e-4, 721)
    q = 2 * kF * np.abs(np.sin(th / 2))
    out = {}
    for name, N in (("remote donors", net), ("GaN background donors", bg)):
        if not N.any():
            out[name] = 0.0
            continue
        s = N > 0
        zs, Ns = z[s], N[s]
        tot = np.zeros_like(q)
        for k, qq in enumerate(q):
            E = np.exp(-qq * np.abs(zq[:, None] - zq[None, :]))
            G = pq @ E @ pq * dz * dz
            F = (np.exp(-qq * np.abs(zs[:, None] - zq[None, :])) @ pq) * dz
            epsq = 1 + qTF / qq * G
            u = QE ** 2 * F / (2 * eps * qq * epsq)
            tot[k] = (Ns * u ** 2).sum() * dz
        out[name] = m / (2 * np.pi * HBAR ** 3) * np.trapezoid((1 - np.cos(th)) * tot, th)
    I4 = (rho ** 2).sum() * dz
    I4b = (rho[z > zi] ** 2).sum() * dz
    for xi in XI_DP:
        out["acoustic, Xi = %.1f eV" % xi] = m * (xi * QE) ** 2 * KB * T / (HBAR ** 3 * RHO * V_L ** 2) * I4
    a, c = bar["a"] * 1e-10, 1.626 * bar["a"] * 1e-10                     # c/a of the alloy, about 1.62
    om = np.sqrt(3) * a ** 2 * c / 4
    for U in U_ALLOY:
        out["alloy, U = %.1f eV" % U] = m * om * RS.X * (1 - RS.X) * (U * QE) ** 2 / HBAR ** 3 * I4b
    # interface roughness (Gaussian correlation, height 1 nm; only ratios between samples are used):
    # |U_q|^2 = (e F)^2 pi Delta^2 L^2 exp(-q^2 L^2 / 4), F = e n_eff / eps, n_eff = n_s / 2 (no depletion
    # charge, which makes the drop from strained to relaxed samples as large as it can be)
    F = QE * 0.5 * n_s / eps
    for L in LAMBDA_IR:
        tot = np.zeros_like(q)
        for k, qq in enumerate(q):
            G = pq @ np.exp(-qq * np.abs(zq[:, None] - zq[None, :])) @ pq * dz * dz
            epsq = 1 + qTF / qq * G
            tot[k] = (QE * F) ** 2 * np.pi * (1e-9) ** 2 * (L * 1e-9) ** 2 * np.exp(-(qq * L * 1e-9) ** 2 / 4) / epsq ** 2
        out["roughness, L = %.1f nm" % L] = m / (2 * np.pi * HBAR ** 3) * np.trapezoid((1 - np.cos(th)) * tot, th)
    mu = {k: (QE / (m * v) * 1e4 if v > 0 else float("inf")) for k, v in out.items()}
    return out, mu, {"penetration_into_barrier": float(rho[z > zi].sum() * dz), "kF_per_nm": kF * 1e-9}


def combine(mu, keys):
    s = sum(1.0 / mu[k] for k in keys if np.isfinite(mu[k]))
    return 1.0 / s if s > 0 else float("inf")


def main():
    d = M.dft()
    gan, bar, eps_c = RS.setup(T, d)
    S = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    phi_B, dsig = S["phi_B_eV"], S["dsig_Cm2"]
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    lines = json.load(open(os.path.join(ROOT, "results", "line_aniso.json")))
    cs = [c for c in lines["shen_77K"] if not c["label"].startswith("check") and "one sign" not in c["label"]]
    out = {"description": __doc__.split("\n\n")[0], "T_K": T, "Xi_eV": XI_DP, "U_alloy_eV": U_ALLOY,
           "N_GaN_background_cm3": N_GAN_BG, "samples": {}}
    certain = ["remote donors", "acoustic, Xi = %.1f eV" % XI_DP[0]]
    for t, n, mu_meas in zip(data["thickness_nm"], data["ns_77K_1e13cm2"], data["mu_77K_cm2Vs"]):
        st, r, x = solve(t, phi_B, dsig, gan, bar, eps_c, n * 1e17)
        rt, mu, info = rates(st, r, gan, bar, n * 1e17, gan_bg=N_GAN_BG)
        floor = combine(mu, certain)
        with_alloy = [combine(mu, certain + ["alloy, U = %.1f eV" % U]) for U in U_ALLOY]
        with_bg = combine(mu, certain + ["GaN background donors"])
        out["samples"][str(t)] = {"ns_1e13cm2": n, "mu_measured_cm2Vs": mu_meas, "extra_sheet_Cm2": x,
                                  "mobility_by_mechanism_cm2Vs": mu, "floor_cm2Vs": floor,
                                  "floor_with_alloy_cm2Vs": with_alloy,
                                  "floor_with_GaN_background_cm2Vs": with_bg, **info}
        print(t, n, mu_meas, {k: round(v) for k, v in mu.items()}, round(floor), [round(v) for v in with_alloy],
              round(with_bg), flush=True)
    strained = [s for t, s in out["samples"].items() if float(t) <= 65]
    out["check_floor_below_measured_scattering_strained"] = all(s["floor_cm2Vs"] > s["mu_measured_cm2Vs"]
                                                                for s in strained)
    rel = out["samples"]["100"]
    ml = [c["rows"][-1]["mobility_lines_cm2Vs"] for c in cs] if cs else []
    if ml:
        res = {}
        for lab, fl in (("floor", rel["floor_cm2Vs"]),
                        ("floor + alloy (U low)", rel["floor_with_alloy_cm2Vs"][0]),
                        ("floor + alloy (U high)", rel["floor_with_alloy_cm2Vs"][1])):
            res[lab] = [1.0 / (1.0 / x + 1.0 / fl) for x in (min(ml), max(ml))]
        out["bare_lines_with_floor_cm2Vs"] = res
        out["bare_lines_alone_cm2Vs"] = [min(ml), max(ml)]
        print(json.dumps(res))
        # How much cleaner than its strained siblings would the relaxed sample have to be for bare ends?
        # Extra scattering = measured minus the floor (Matthiessen). Bare ends must reach the measured
        # mobility within the 10 percent spread of similar samples.
        target = 0.9 * rel["mu_measured_cm2Vs"]
        lines_hi = max(ml)
        room = 1.0 / target - 1.0 / lines_hi - 1.0 / rel["floor_cm2Vs"]
        ext = {t: 1.0 / s["mu_measured_cm2Vs"] - 1.0 / s["floor_cm2Vs"] for t, s in out["samples"].items()
               if float(t) <= 65}
        out["target_cm2Vs"] = target
        out["extra_mobility_strained_cm2Vs"] = {t: 1.0 / v for t, v in ext.items()}
        out["extra_mobility_relaxed_allowed_min_cm2Vs"] = 1.0 / room if room > 0 else None
        if room > 0:
            out["factor_cleaner_needed"] = [min(ext.values()) / room, max(ext.values()) / room]
        # the most the extra scattering can fall from strained to relaxed samples: all of it roughness,
        # which weakens with the field; Coulomb scattering grows at lower density
        drop = {}
        for L in LAMBDA_IR:
            k = "roughness, L = %.1f nm" % L
            drop[str(L)] = [rel["mobility_by_mechanism_cm2Vs"][k] / s["mobility_by_mechanism_cm2Vs"][k]
                            for t, s in out["samples"].items() if float(t) <= 65]
        out["roughness_drop_factor_by_L"] = {k: [min(v), max(v)] for k, v in drop.items()}
        best = max(max(v) for v in drop.values())
        out["roughness_drop_factor_max"] = best
        mu_best = [1.0 / (1.0 / x + 1.0 / rel["floor_cm2Vs"] + min(ext.values()) / best) for x in (min(ml), max(ml))]
        out["bare_ends_best_case_cm2Vs"] = mu_best
        print("target", target, "needed factor", out.get("factor_cleaner_needed"), "roughness drop max", best,
              "bare best", mu_best, out["roughness_drop_factor_by_L"])
    json.dump(out, open(os.path.join(ROOT, "results", "mobility_floor.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
