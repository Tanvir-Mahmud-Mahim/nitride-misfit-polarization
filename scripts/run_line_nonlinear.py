"""Mobility limits with nonlinear screening and thermal spread.

scripts/run_line_exact.py treats each misfit line exactly as a barrier for the electrons, but takes
the shape of that barrier from linear (Thomas-Fermi) screening and puts all electrons at the Fermi
energy. Two things that leaves out are added here.

1. Nonlinear screening. Near a strongly charged line the potential energy U(x) rises above the
   Fermi energy and the electron sheet is emptied in a strip; linear screening would instead give a
   negative density there. Here the density follows the local Fermi level,
       n(x) = D kT ln(1 + exp((E_F - U(x)) / kT)),   D = m / (pi hbar^2),
   and U(x) is the potential energy of the line plus that of the displaced electrons, with the same
   Fang-Howard form factors as the linear treatment:
       U(q) = e^2 [lambda F(q) + G(q) dn(q)] / (2 eps q),
   solved self-consistently on a periodic grid (Fourier transform along x, the direction across the
   line). For weak lines the result equals the linear potential of run_line_exact.py (checked).
2. Thermal spread. At 77 K the electrons occupy energies within a few kT of E_F. The transport
   time is averaged as <tau> = int tau(E) E (-df/dE) dE / int f dE (two-dimensional gas, constant
   density of states), with tau(E) from the exact reflection at each energy.

The sign of the line matters once scattering is treated exactly: a negative line (the Shen samples,
Lambda < 0) repels electrons and is a barrier; a positive line (the compressed Elwaradi barriers)
attracts them and is a well, which reflects far less. Both are computed.

Outputs results/line_nonlinear.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from nmp import lines  # noqa: E402
import run_line_exact as X  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
HBAR, M0, QE, EPS0, KB = lines.HBAR, lines.M0, lines.QE, lines.EPS0, 1.380649e-23


def form_factors(q, n_s, m_rel, eps_r):
    b = lines.fang_howard_b(n_s, m_rel, eps_r)
    qa = np.abs(q)
    F = (b / (b + qa)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * qa + 3 * b * qa ** 2) / (8 * (b + qa) ** 3)
    return F, G


def density(U, EF, kT, D):
    """Sheet density (m^-2) at potential energy U (J), Fermi-Dirac at temperature kT."""
    a = (EF - U) / kT
    return D * kT * np.where(a > 40, a, np.log1p(np.exp(np.minimum(a, 40))))


def solve_potential(lam_e, n_s, m_rel, eps_r, T, sign=+1, L=4e-6, N=2 ** 15, linear=False):
    """Self-consistent potential energy U(x) (J) of electrons near a line of lam_e electrons per nm.
    sign=+1: negative line (repels electrons); sign=-1: positive line (attracts). Returns x, U."""
    eps = eps_r * EPS0
    m = m_rel * M0
    D = m / (np.pi * HBAR ** 2)
    kT = KB * T
    # Fermi energy that gives n_s far from the line at this temperature
    y = n_s / (D * kT)
    EF = kT * (y + np.log1p(-np.exp(-y)))
    x = (np.arange(N) - N // 2) * (L / N)
    q = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    F, G = form_factors(q, n_s, m_rel, eps_r)
    lam = sign * lam_e * 1e9                                  # electrons per m, + repels
    DT = D / (1 + np.exp(-EF / kT))                           # dn/d(-U) at U = 0
    c = 2 * eps * np.abs(q) / QE ** 2
    phase = np.exp(-1j * q * x[0])                            # line at x = 0
    lam_q = lam * phase * N / L                               # transform of lam delta(x) on the grid
    n0 = density(0.0, EF, kT, D)
    Cx = np.zeros(N)
    U = None
    for it in range(4000):
        Cq = np.fft.fft(Cx)
        Uq = (lam_q * F + G * Cq) / (c + G * DT)
        Unew = np.real(np.fft.ifft(Uq))
        if linear:
            U = Unew
            break
        dn = density(Unew, EF, kT, D) - n0
        Cnew = dn + DT * Unew
        err = np.max(np.abs(Cnew - Cx)) / n_s
        Cx = Cx + 0.3 * (Cnew - Cx)
        U = Unew
        if err < 1e-10:
            break
    return x, U, EF, it


def reflection_vec(k_list, x, U, m_rel):
    """Transfer-matrix reflection for many incident normal wave numbers at once (same method as
    run_line_exact.reflection, vectorized over k)."""
    m = m_rel * M0
    k0 = np.asarray(k_list, dtype=float)
    E = HBAR ** 2 * k0 ** 2 / (2 * m)
    dx = x[1] - x[0]
    M11 = np.ones_like(k0, dtype=complex)
    M12 = np.zeros_like(M11)
    M21 = np.zeros_like(M11)
    M22 = np.ones_like(M11)
    kl = k0.astype(complex)
    for j in range(len(x)):
        kj = np.sqrt(2 * m * (E - U[j] + 0j)) / HBAR
        kj = np.where(np.abs(kj) < 1e-6, 1e-6, kj)
        r = kj / kl
        d11, d12 = 0.5 * (1 + r), 0.5 * (1 - r)
        p1, p2 = np.exp(1j * kj * dx), np.exp(-1j * kj * dx)
        a11, a12 = (M11 * d11 + M12 * d12) * p1, (M11 * d12 + M12 * d11) * p2
        a21, a22 = (M21 * d11 + M22 * d12) * p1, (M21 * d12 + M22 * d11) * p2
        # renormalize to avoid overflow under deep barriers (ratios are what matter)
        s = np.maximum(np.maximum(np.abs(a11), np.abs(a12)), np.maximum(np.abs(a21), np.abs(a22)))
        M11, M12, M21, M22 = a11 / s, a12 / s, a21 / s, a22 / s
        kl = kj
    r = k0 / kl
    d11, d12 = 0.5 * (1 + r), 0.5 * (1 - r)
    T11 = M11 * d11 + M12 * d12
    T21 = M21 * d11 + M22 * d12
    return np.minimum(np.abs(T21 / T11) ** 2, 1.0)


def window(x, U, EF, tol=1e-4, step=0.1e-9):
    """Resample U on a uniform grid of the region where |U| > tol E_F (at least +-20 nm)."""
    big = np.where(np.abs(U) > tol * EF)[0]
    W = min(300e-9, max(20e-9, np.max(np.abs(x[big])) if len(big) else 0.0))
    xs = np.arange(-W, W + step / 2, step)
    return xs, np.interp(xs, x, U)


def tau_random(kF_list, vF_list, L_A, xs, Us, m_rel, nal=96):
    """1/tau for random lines at several energies (k, v), exact reflection."""
    al = (np.arange(nal) + 0.5) * (np.pi / 2 / nal)
    c = np.cos(al)
    out = []
    for k, v in zip(kF_list, vF_list):
        R = reflection_vec(k * c, xs, Us, m_rel)
        out.append(v * L_A * 4 * np.sum(c * R * 2 * c ** 2) * (np.pi / 2 / nal) / (2 * np.pi))
    return np.array(out)


def thermal_tau(L_A, xs, Us, m_rel, EF, T, nE=41):
    """Thermally averaged transport time for random lines (lines alone), and tau at E_F."""
    m = m_rel * M0
    kT = KB * T
    E = np.linspace(max(EF - 8 * kT, 0.05 * EF), EF + 8 * kT, nE)
    k = np.sqrt(2 * m * E) / HBAR
    v = HBAR * k / m
    rates = tau_random(k, v, L_A, xs, Us, m_rel)
    f = 1 / (1 + np.exp((E - EF) / kT))
    mdf = f * (1 - f) / kT
    D = m / (np.pi * HBAR ** 2)
    n = D * kT * np.log1p(np.exp(EF / kT))
    tau_avg = D * np.trapezoid(E * mdf / rates, E) / n
    kF = np.sqrt(2 * m * EF) / HBAR
    rF = tau_random([kF], [HBAR * kF / m], L_A, xs, Us, m_rel)[0]
    return tau_avg, 1 / rF, E, rates


def analyse(label, n_s, mu, mu_refs, L_A, m_rel, eps_r, T, lam_bare, lams, sign):
    m = m_rel * M0
    rows = []
    for lam_e in lams:
        x, U, EF, it = solve_potential(lam_e, n_s, m_rel, eps_r, T, sign=sign)
        xs, Us = window(x, U, EF)
        t_avg, t_F, _, _ = thermal_tau(L_A, xs, Us, m_rel, EF, T)
        # depleted strip: where the density falls below half its far value
        D = m / (np.pi * HBAR ** 2)
        n_loc = density(U, EF, KB * T, D)
        dep = x[n_loc < 0.5 * n_s]
        rows.append({"Lambda_e_per_nm": lam_e, "iterations": it, "peak_U_over_EF": float(np.max(np.abs(U)) / EF),
                     "strip_below_half_density_nm": float(dep.max() - dep.min()) * 1e9 if len(dep) else 0.0,
                     "tau_lines_thermal_ps": t_avg * 1e12, "tau_lines_EF_ps": t_F * 1e12,
                     "mobility_lines_thermal_cm2Vs": QE * t_avg / m * 1e4,
                     "mobility_lines_EF_cm2Vs": QE * t_F / m * 1e4})
        print(label, json.dumps(rows[-1]), flush=True)
    lam = np.array(lams)
    t = np.array([r["tau_lines_thermal_ps"] for r in rows]) * 1e-12
    tau_meas = mu * 1e-4 * m / QE

    def cross(tt):
        if tt.min() > tau_meas:
            return None
        i = int(np.argmax(tt <= tau_meas))
        return float(lam[0]) if i == 0 else float(np.interp(-tau_meas, -tt[i - 1:i + 1], lam[i - 1:i + 1]))
    est = []
    mu_bare_ref = []
    i_b = int(np.argmin(np.abs(lam - lam_bare)))
    for mr in mu_refs:
        tb = mr * 1e-4 * m / QE
        tt = 1 / (1 / t + 1 / tb)                      # rates added (Matthiessen)
        est.append(cross(tt))
        mu_bare_ref.append(float(QE / m * 1 / (1 / t[i_b] + 1 / tb) * 1e4))
    return {"label": label, "sign": "repels electrons (barrier)" if sign > 0 else "attracts electrons (well)",
            "T_K": T, "n_s_cm2": n_s / 1e4, "mu_cm2Vs": mu, "mu_ref_cm2Vs": mu_refs, "L_A_per_cm": L_A / 100,
            "Lambda_bare_e_per_nm": lam_bare, "rows": rows,
            "Lambda_strict_e_per_nm": cross(t), "Lambda_estimate_e_per_nm": est,
            "mobility_bare_lines_only_cm2Vs": rows[i_b]["mobility_lines_thermal_cm2Vs"],
            "Lambda_used_for_bare_e_per_nm": float(lam[i_b]),
            "mobility_bare_with_reference_cm2Vs": mu_bare_ref}


def main():
    d = M.dft()
    gan, bar, eps_c = S.setup(77.0, d)
    m_rel, eps_r = gan["me"], gan["eps"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    mob = sh["mobility"]
    n_s = mob["n2DEG_relaxed"] * 1e4
    L_A = sh["L_A_per_cm"] * 100.0
    lam_bare = abs(sh["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
    out = {"description": __doc__.split("\n\n")[0]}

    # check 1: the linear version of the solver equals the linear potential of run_line_exact.py
    x, Ul, EF, _ = solve_potential(1.0, n_s, m_rel, eps_r, 0.01, linear=True)
    xr = np.linspace(-40e-9, 40e-9, 161)
    V1 = X.real_space(n_s, m_rel, eps_r, xr) * QE / 1e-9
    Ui = np.interp(xr, x, Ul)
    out["check_linear_vs_run_line_exact"] = float(np.max(np.abs(Ui - V1)) / np.max(np.abs(V1)))
    # check 2: weak line, nonlinear = linear
    x, Un, EF, _ = solve_potential(0.02, n_s, m_rel, eps_r, 77.0)
    x, Ul2, _, _ = solve_potential(0.02, n_s, m_rel, eps_r, 77.0, linear=True)
    out["check_weak_line_nonlinear_vs_linear"] = float(np.max(np.abs(Un - Ul2)) / np.max(np.abs(Ul2)))
    # check 3: screening is complete (displaced electrons per length = line charge)
    D = m_rel * M0 / (np.pi * HBAR ** 2)
    x, U3, EF3, _ = solve_potential(2.0, n_s, m_rel, eps_r, 77.0)
    n0 = density(0.0, EF3, KB * 77.0, D)
    out["check_neutrality_2e_per_nm"] = float(-np.sum(density(U3, EF3, KB * 77.0, D) - n0) * (x[1] - x[0]) / 2e9)
    # check 4: vectorized reflection equals the validated scalar routine of run_line_exact.py
    xs, Us = window(x, U3, EF3)
    kt = np.sqrt(2 * np.pi * n_s) * np.array([0.2, 0.5, 0.9])
    xs1 = np.linspace(-40e-9, 40e-9, 801)
    U1 = np.interp(xs1, xr, V1) * 0.3
    out["check_reflection_vectorized"] = float(np.max(np.abs(
        reflection_vec(kt, xs1, U1, m_rel) - np.array([X.reflection(k, xs1, U1, m_rel) for k in kt]))))
    # check 5: wells and barriers of Poschl-Teller shape, V = -+V0 sech^2(x/a), against the exact
    # transmission T = sinh^2(pi k a) / (sinh^2(pi k a) + cos^2(pi sqrt(1/4 - g))), g = 2 m V0 a^2 / hbar^2
    # (cos -> cosh(pi sqrt(g - 1/4)) for barriers with g > 1/4)
    mm = 0.2 * M0
    a = 1.5e-9
    xp = np.arange(-40e-9, 40e-9, 0.02e-9)
    kp = np.array([0.05, 0.15, 0.3, 0.6]) * 1e9
    worst = 0.0
    for V0 in (0.05 * QE, 0.2 * QE, 0.5 * QE):
        for sgn in (-1, 1):
            g = sgn * 2 * mm * V0 * a ** 2 / HBAR ** 2          # g < 0: well
            cc = np.cosh(np.pi * np.sqrt(g - 0.25)) if g > 0.25 else np.cos(np.pi * np.sqrt(0.25 - g))
            sh2 = np.sinh(np.pi * kp * a) ** 2
            R_exact = 1 - sh2 / (sh2 + cc ** 2)
            R_num = reflection_vec(kp, xp, sgn * V0 / np.cosh(xp / a) ** 2, 0.2)
            worst = max(worst, float(np.max(np.abs(R_num - R_exact))))
    out["check_poschl_teller_wells_and_barriers"] = worst
    print(json.dumps(out, indent=1), flush=True)
    if os.environ.get("CHECKS_ONLY"):
        return

    # sign test: the same line density and electron sheet as the relaxed Shen sample, with lines
    # that repel (negative) or attract (positive) electrons; lines alone, random directions, 77 K
    m = m_rel * M0
    out["sign_test_shen_sheet"] = []
    for lam_e in (0.3, 0.64, 0.84, 1.3):
        row = {"Lambda_abs_e_per_nm": lam_e}
        for sgn, key in ((1, "repelling"), (-1, "attracting")):
            x, U, EF, _ = solve_potential(lam_e, n_s, m_rel, eps_r, 77.0, sign=sgn)
            xs, Us = window(x, U, EF)
            t_avg = thermal_tau(L_A, xs, Us, m_rel, EF, 77.0)[0]
            row["mobility_" + key + "_cm2Vs"] = QE * t_avg / m * 1e4
        out["sign_test_shen_sheet"].append(row)
        print("sign test", json.dumps(row), flush=True)

    lams = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 2.0, 2.65]
    out["shen_77K"] = analyse("Shen 77 K", n_s, mob["mu2DEG_relaxed"], mob["mu2DEG_pseudomorphic"], L_A,
                              m_rel, eps_r, 77.0, lam_bare, lams, +1)
    b83 = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_83"]
    m83 = b83["mobility"]
    out["shen_77K_mu2_83"] = analyse("Shen 77 K, barrier mobility 83", m83["n2DEG_relaxed"] * 1e4,
                                     m83["mu2DEG_relaxed"], m83["mu2DEG_pseudomorphic"], b83["L_A_per_cm"] * 100.0,
                                     m_rel, eps_r, 77.0, lam_bare, lams, +1)
    # Elwaradi: compressed barriers, positive lines that attract electrons
    g3 = M.algan(0.0, 300.0, d)
    el = json.load(open(os.path.join(ROOT, "results", "elwaradi_analysis.json")))["mobility_t20"]
    out["elwaradi_300K"] = {}
    for key, v in el.items():
        lb = abs(v["Lambda_bare_e_per_nm"])
        out["elwaradi_300K"][key] = analyse("Elwaradi " + key, 2.2e16, 310.0, [460.0], v["L_A_per_cm"] * 100.0,
                                            g3["me"], g3["eps"], 300.0, lb, [0.5, 1.0, 2.0, round(lb, 2)], -1)
    json.dump(out, open(os.path.join(ROOT, "results", "line_nonlinear.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
