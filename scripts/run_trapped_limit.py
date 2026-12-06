"""How many electrons can a misfit line trap next to an electron gas, and how a gate would show it.

If the line charge of the relaxed Shen sample is made of electrons trapped in states on the line, the
trapped electrons repel each other. A new electron is trapped only while the state, raised by the
electrostatic energy of the electrons already there, still lies below the Fermi level. With trapped
charge q per length (q > 0 for electrons) and a state at depth D below the Fermi level (D measured at
zero line charge),

    D = q u + k T ln[f / (1 - f)],   f = q d (occupied share of the sites, one per lattice spacing d),

where u is the electrostatic energy of one trapped electron per unit line charge. This is the picture
of Read (Phil. Mag. 45, 775 (1954)) used for threading dislocations in GaN; here the screening comes
from the electron gas next to the line.

u is computed for a straight line in the interface plane with the same screening as the mobility
limits (src/nmp/lines.py): Thomas-Fermi screening by the electron gas with the Fang-Howard form
factors. The potential of a line of charge lam has the in-plane transform lam / (2 eps q); the electron
gas, whose distribution has the form factor F(q) = (b/(b+q))^3 seen from the interface, screens it,

    phi(q) = lam / (2 eps q) * [1 - (q_TF F(q)^2 / q) / (1 + q_TF G(q) / q)],

and the energy of a trapped electron is the potential averaged over a Gaussian core of radius r0
(factor exp(-q^2 r0^2 / 2)), u = e^2/(pi lam) int_0^inf phi(q) exp(-q^2 r0^2/2) dq. r0 = 0.15 to 0.5 nm.
Check: if the line instead empties a strip of width w = q/n_s of the gas (no linear screening), the
energy is (e / 2 pi eps) ln(w / r0) per unit line charge; the two agree within 1 percent here.

Gate test. A gate that changes the electron density by dn moves the Fermi level against the band edge
at the interface by dE = (pi hbar^2 / m + dE0/dn) dn, with E0 the lowest-subband energy of the
triangular well (Ambacher et al., J. Appl. Phys. 87, 334 (2000)). Trapped charge then changes by
dq = dE / u, bound charge does not. Of the electrons the gate adds, the share
eta = L_A dq / (dn + L_A dq) goes onto the lines. Lines and electron sheet lie in nearly the same plane,
so the capacitance hardly changes, but the Hall density of a relaxed sample would follow the gate more
slowly, by eta, than the charge from capacitance-voltage data; bound charge gives no such deficit.

States spread in energy. For any spread of trap levels, with g the number of levels per energy and
length at the point where they are being filled, dq/dE = 1/(u + 1/g) <= 1/u: the repulsion u caps the
response, and a spread (smaller g) only lowers it. The single sharp level, partly filled, is the
largest response; the gate share above is therefore an upper limit for trapped charge. For levels
filled below the Fermi level and empty above it with a gap (g -> 0), trapped charge would not respond
either. The script checks this with Gaussian spreads of width s of the levels (one site per lattice
spacing), each centred so that the trapped charge equals the estimated |Lambda|.

usage: python3 scripts/run_trapped_limit.py -> results/trapped_limit.json
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

HBAR, M0, QE, EPS0, KB = 1.054571817e-34, 9.1093837015e-31, 1.602176634e-19, 8.8541878128e-12, 1.380649e-23
M_REL, EPS_R = 0.20, 10.4               # as in the mobility limits
A_ALGAN = (0.22 * 3.112 + 0.78 * 3.189) * 1e-10   # lattice constant of Al0.22Ga0.78N (Vegard), site spacing


def r3(x):
    return float("%.3g" % x)


def fh_b(n):
    m, eps = M_REL * M0, EPS_R * EPS0
    return (33 * m * QE ** 2 * (11 * n / 32) / (8 * eps * HBAR ** 2)) ** (1 / 3)


def u_per_charge(n, r0):
    """Energy (eV) of one trapped electron per unit line charge (per e/nm)."""
    m, eps = M_REL * M0, EPS_R * EPS0
    b = fh_b(n)
    qtf = m * QE ** 2 / (2 * np.pi * eps * HBAR ** 2)
    q = np.logspace(4, 12, 400001)                       # 1/m
    F = (b / (b + q)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * q + 3 * b * q ** 2) / (8 * (b + q) ** 3)
    lam = QE / 1e-9                                      # 1 e per nm, C/m
    phi = lam / (2 * eps * q) * (1 - (qtf * F ** 2 / q) / (1 + qtf * G / q))
    phi0 = np.trapezoid(phi * np.exp(-(q * r0) ** 2 / 2), q) / np.pi   # V
    return phi0                                          # eV per (e/nm) for one electron


def unscreened_check(r0, R=1e-6):
    """Line in a uniform dielectric, grounded at distance R: (lam / 2 pi eps) ln(R / r0) roughly."""
    eps = EPS_R * EPS0
    lam = QE / 1e-9
    return lam / (2 * np.pi * eps) * np.log(R / r0)


def e_fermi_minus_ec(n):
    """E_F - E_c at the interface (eV): lowest subband (triangular well) plus the 2D Fermi energy."""
    m, eps = M_REL * M0, EPS_R * EPS0
    e0 = (9 * np.pi * HBAR * QE ** 2 * n / (8 * eps * np.sqrt(8 * m))) ** (2 / 3) / QE
    return e0 + np.pi * HBAR ** 2 * n / m / QE


def spread_response(u, lam, s, kT, a_nm):
    """Trapped charge response dq/dE (e/nm per eV) for levels with a Gaussian spread s (eV), one site
    per lattice spacing a_nm, centred so that the trapped charge is lam (e/nm) at E = 0."""
    N = 1.0 / a_nm
    if s == 0:
        x = np.array([0.0]); w = np.array([1.0])
    else:
        x = np.linspace(-6 * s, 6 * s, 4001); w = np.exp(-x ** 2 / (2 * s * s)); w /= w.sum()

    def q_of(d0, shift):
        # self-consistent trapped charge: level at depth d0 + x below E_F, raised by q u
        lo, hi = 0.0, N
        for _ in range(80):
            q = 0.5 * (lo + hi)
            occ = 1.0 / (1.0 + np.exp(np.clip((-(d0 + x + shift) + q * u) / kT, -700, 700)))
            if N * np.dot(w, occ) > q:
                lo = q
            else:
                hi = q
        return 0.5 * (lo + hi)
    lo, hi = -5.0, 10.0
    for _ in range(80):
        d0 = 0.5 * (lo + hi)
        if q_of(d0, 0.0) < lam:
            lo = d0
        else:
            hi = d0
    d0 = 0.5 * (lo + hi)
    h = 1e-3
    return (q_of(d0, h) - q_of(d0, -h)) / (2 * h), d0


def main():
    sa = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"]["0.5"]["fit_B"]
    lam, sig = abs(sa["values"]["Lambda_e_per_nm"]), sa["sigma"]["Lambda_e_per_nm"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))
    n_rel = 0.645e17                                     # m^-2, measured 77 K 2DEG of the relaxed sample (mu2 = 0)
    R, epsc = 0.78, None
    # line length per area of the relaxed sample (Eq. 1 of the Letter)
    x = sh["x"]
    a_gan, a_aln = 3.189, 3.112
    a_f = x * a_aln + (1 - x) * a_gan
    epsc = (a_gan - a_f) / a_f
    L_A = 2 * R * epsc / (a_f * 1e-10)                  # 1/m
    out = {"description": __doc__.split("\n\n")[0], "Lambda_e_per_nm": r3(lam), "sigma_e_per_nm": r3(sig),
           "n_s_cm2": n_rel * 1e-4, "L_A_per_cm": r3(L_A * 1e-2), "m_rel": M_REL, "eps_r": EPS_R}
    kT = KB * 77 / QE
    rows = {}
    for r0 in (0.15e-9, 0.25e-9, 0.5e-9):
        u = u_per_charge(n_rel, r0)
        w = lam * 1e9 / n_rel                           # m, width of the strip the line empties (q / n)
        u_depl = QE / 1e-9 / (2 * np.pi * EPS_R * EPS0) * np.log(w / r0)
        row = {"u_eV_per_e_per_nm": r3(u), "u_depletion_check": r3(u_depl),
               "unscreened_at_1um_eV_per_e_per_nm": r3(unscreened_check(r0))}
        for lab, q in (("central", lam), ("minus_1sd", lam - sig), ("plus_1sd", lam + sig)):
            f = q * A_ALGAN * 1e9
            D = q * u + kT * np.log(f / (1 - f))
            row["depth_below_EF_eV_" + lab] = r3(D)
        row["site_share_central"] = r3(lam * A_ALGAN * 1e9)
        # gate: dq/dn from dE/dn (finite difference) and u at the new density
        dn = 1e15                                       # m^-2 (1e11 cm^-2)
        dE = e_fermi_minus_ec(n_rel + dn) - e_fermi_minus_ec(n_rel - dn)
        dq_dn = dE / (2 * dn) / u                        # (e/nm) per m^-2
        share = L_A * dq_dn * 1e9 / (1 + L_A * dq_dn * 1e9)
        row["dEF_per_1e12cm2_meV"] = r3(dE / (2 * dn) * 1e16 * 1e3)
        row["dq_per_1e12cm2_e_per_nm"] = r3(dq_dn * 1e16)
        row["gate_share_on_lines"] = r3(share)
        # the same with the trap levels spread in energy: the response can only fall
        sp = {}
        for s_ in (0.0, 0.05, 0.1, 0.2, 0.4):
            dqdE, d0 = spread_response(u, lam, s_, kT, A_ALGAN * 1e9)
            dq_dn_s = dqdE * dE / (2 * dn)
            sh_s = L_A * dq_dn_s * 1e9 / (1 + L_A * dq_dn_s * 1e9)
            sp["s=%.2feV" % s_] = {"dq_dE_over_1_over_u": r3(dqdE * u), "gate_share": r3(sh_s),
                                   "centre_depth_eV": r3(d0)}
        row["spread_levels"] = sp
        rows["r0=%.2fnm" % (r0 * 1e9)] = row
        print(r0, row, flush=True)
    out["rows"] = rows
    out["E_F_minus_Ec_eV"] = r3(e_fermi_minus_ec(n_rel))
    shares = [v["gate_share_on_lines"] for v in rows.values()]
    depths = [v["depth_below_EF_eV_central"] for v in rows.values()]
    out["summary"] = {"depth_central_eV": [min(depths), max(depths)],
                      "depth_1sd_eV": [min(v["depth_below_EF_eV_minus_1sd"] for v in rows.values()),
                                       max(v["depth_below_EF_eV_plus_1sd"] for v in rows.values())],
                      "gate_share": [min(shares), max(shares)],
                      "gate_share_spread_0.2eV": [min(v["spread_levels"]["s=0.20eV"]["gate_share"] for v in rows.values()),
                                                  max(v["spread_levels"]["s=0.20eV"]["gate_share"] for v in rows.values())],
                      "gate_share_spread_0.4eV": [min(v["spread_levels"]["s=0.40eV"]["gate_share"] for v in rows.values()),
                                                  max(v["spread_levels"]["s=0.40eV"]["gate_share"] for v in rows.values())],
                      "response_never_above_1_over_u": all(x["dq_dE_over_1_over_u"] <= 1.0 + 1e-9
                                                           for v in rows.values() for x in v["spread_levels"].values())}
    print(json.dumps(out["summary"]))
    json.dump(out, open(os.path.join(ROOT, "results", "trapped_limit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
