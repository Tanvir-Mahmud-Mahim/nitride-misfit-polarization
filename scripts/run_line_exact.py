"""Beyond the Born approximation: how strongly can a charged misfit line scatter?

The mobility limits of the paper (src/nmp/lines.py) use the Born approximation with linear
screening. A straight line in the plane of the electron sheet is, for an electron, a one-dimensional
barrier across its path: the electron keeps its momentum along the line and is either transmitted or
reflected (k_perp -> -k_perp). For lines of random orientation and length L_A per area, an electron
of speed v meets lines at angle alpha (between its velocity and the line normal) and

    1/tau_tr = v L_A (1/2pi) int_0^{2pi} d alpha |cos alpha| R(k cos alpha) 2 cos^2 alpha,

because a reflection turns the velocity by pi - 2 alpha (1 - cos = 2 cos^2 alpha). With the Born
reflection R_B(k_perp) = (m V(2 k_perp) / (hbar^2 k_perp))^2, V(q) the transform of the screened line
potential across the line, this is exactly the rate of src/nmp/lines.py (checked below). The exact
R follows from the same potential in real space by a transfer-matrix calculation, and R <= 1 caps the
rate at the value for lines that reflect every electron,

    1/tau_max = (8 / 3 pi) v L_A.

Outputs results/line_exact.json: Born and exact rates against the line charge for the relaxed Shen
sample (77 K), the maximum rate, the mobilities they give, and the line charges at which the exact
rate reaches the measured total and the extra (relative to the strained samples) scattering.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from nmp import lines  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
HBAR, M0, QE, EPS0 = lines.HBAR, lines.M0, lines.QE, lines.EPS0


def screened_transform(q, n_s, m_rel, eps_r):
    """V(q) per unit line charge (J m per C/m): e F(q) / (2 eps (q + q_TF G(q)))."""
    eps = eps_r * EPS0
    m = m_rel * M0
    b = lines.fang_howard_b(n_s, m_rel, eps_r)
    F = (b / (b + q)) ** 3
    G = (8 * b ** 3 + 9 * b ** 2 * q + 3 * b * q ** 2) / (8 * (b + q) ** 3)
    qtf = m * QE ** 2 / (2 * np.pi * eps * HBAR ** 2)
    return QE * F / (2 * eps * (q + qtf * G))


def real_space(n_s, m_rel, eps_r, x):
    """V(x) per unit line charge: (1/pi) int_0^inf V(q) cos(q x) dq."""
    q = np.concatenate([np.linspace(1e3, 1e9, 200001)[:-1], np.logspace(9, 12, 60001)])
    Vq = screened_transform(q, n_s, m_rel, eps_r)
    out = np.empty_like(x)
    for i, xi in enumerate(x):
        out[i] = np.trapezoid(Vq * np.cos(q * xi), q) / np.pi
    return out


def reflection(kperp, x, U, m_rel):
    """Exact reflection probability of a plane wave (k_perp) on the potential energy U(x) (J),
    piecewise constant on the grid x, by transfer matrices."""
    m = m_rel * M0
    E = HBAR ** 2 * kperp ** 2 / (2 * m)
    k = np.sqrt(2 * m * (E - U + 0j)) / HBAR
    k = np.where(np.abs(k) < 1e-6, 1e-6, k)
    dx = x[1] - x[0]
    k0 = kperp
    # amplitudes (A, B) of exp(ikx), exp(-ikx); propagate from the right (transmitted wave only)
    Mtot = np.eye(2, dtype=complex)
    kl = k0
    for j in range(len(x)):
        kj = k[j]
        # interface from region with kl to region kj at the left edge of cell j, then propagation
        D = 0.5 * np.array([[1 + kj / kl, 1 - kj / kl], [1 - kj / kl, 1 + kj / kl]])
        P = np.array([[np.exp(1j * kj * dx), 0], [0, np.exp(-1j * kj * dx)]])
        Mtot = Mtot @ D @ P
        kl = kj
    D = 0.5 * np.array([[1 + k0 / kl, 1 - k0 / kl], [1 - k0 / kl, 1 + k0 / kl]])
    Mtot = Mtot @ D
    # incoming (1, r) on the left, (t, 0) on the right: (1, r) = Mtot (t, 0)
    t = 1 / Mtot[0, 0]
    r = Mtot[1, 0] * t
    return float(min(abs(r) ** 2, 1.0))


def rate(kF, vF, L_A, Rfun, nal=400):
    al = (np.arange(nal) + 0.5) * (np.pi / 2 / nal)       # 0 .. pi/2, times 4 by symmetry
    c = np.cos(al)
    R = np.array([Rfun(kF * ci) for ci in c])
    return vF * L_A * 4 * np.sum(c * R * 2 * c ** 2) * (np.pi / 2 / nal) / (2 * np.pi)


def R_table(n_s, m_rel, eps_r, lam_e, x, V1, kF, nk=240):
    """Exact reflection on a grid of normal wave numbers 0 < k_n <= k_F, for interpolation."""
    kn = np.linspace(kF / nk, kF, nk)
    U = V1 * lam_e * QE / 1e-9
    return kn, np.array([reflection(k, x, U, m_rel) for k in kn])


def tau_families(kF, m_rel, fams, kn_tab, R_tab, tau_b=None, N=1200):
    """Linearized Boltzmann equation on the Fermi circle for families of straight lines (normal
    angle in degrees, length per area), each reflecting an electron of normal wave number k_n with
    the exact probability R(k_n): rate n_L (hbar k_n / m) R(k_n) to the mirror state. Same structure
    as scripts/run_line_network_check.py, with the exact R in place of the Born one."""
    m = m_rel * M0
    phi = (np.arange(N) + 0.5) * 2 * np.pi / N
    A = np.eye(N) / tau_b if tau_b else np.zeros((N, N))
    for thd, nL in fams:
        th = np.radians(thd)
        kn = kF * np.abs(np.cos(phi - th))
        Gam = nL * HBAR * kn / m * np.interp(kn, kn_tab, R_tab, left=R_tab[0])
        mirror = np.mod(2 * th + np.pi - phi, 2 * np.pi)
        j = np.rint(mirror / (2 * np.pi / N) - 0.5).astype(int) % N
        A[np.arange(N), np.arange(N)] += Gam
        A[np.arange(N), j] -= Gam
    if tau_b:
        chi = np.linalg.solve(A, np.cos(phi))
    else:
        chi = np.linalg.lstsq(A, np.cos(phi), rcond=None)[0]
        chi -= chi.mean()
    return 2 * np.mean(chi * np.cos(phi))


def geometries(L_A):
    rand = [(th, L_A / 120) for th in np.arange(120) * 1.5]
    net = [(th, L_A / 3) for th in (0.0, 60.0, 120.0)]
    mix = [(th, 0.9 * L_A / 3) for th in (0.0, 60.0, 120.0)] + [(th, 0.1 * L_A / 120) for th in np.arange(120) * 1.5]
    return {"random": rand, "straight, three directions": net, "straight, a tenth random": mix}


def bounds(label, n_s, mu, mu_refs, L_A, m_rel, eps_r, lam_bare, lams):
    """Exact mobility limits for one sample: line charge at which the lines alone (strict) or the
    lines plus the scattering of the reference samples (estimate) give the measured mobility, and
    the mobility bare ends would give, for each line geometry."""
    m = m_rel * M0
    kF = np.sqrt(2 * np.pi * n_s)
    x = np.linspace(-40e-9, 40e-9, 1601)
    V1 = real_space(n_s, m_rel, eps_r, x)
    tau_meas = mu * 1e-4 * m / QE
    tau_bs = [mr * 1e-4 * m / QE for mr in mu_refs]
    tabs = {lam: R_table(n_s, m_rel, eps_r, lam, x, V1, kF) for lam in sorted(set(list(lams) + [lam_bare]))}
    out = {"label": label, "n_s_cm2": n_s / 1e4, "mu_cm2Vs": mu, "mu_ref_cm2Vs": mu_refs,
           "L_A_per_cm": L_A / 100, "Lambda_bare_e_per_nm": lam_bare, "geometries": {}}
    for gname, fams in geometries(L_A).items():
        t_lines = np.array([tau_families(kF, m_rel, fams, *tabs[l]) for l in lams])
        t_bg = [np.array([tau_families(kF, m_rel, fams, *tabs[l], tau_b=tb) for l in lams]) for tb in tau_bs]

        def cross(tt):
            # tau falls with the line charge; first lambda where tau <= tau_meas
            if tt.min() > tau_meas:
                return None
            i = int(np.argmax(tt <= tau_meas))
            if i == 0:
                return float(lams[0])
            return float(np.interp(-tau_meas, -tt[i - 1:i + 1], lams[i - 1:i + 1]))
        tb_bare = [tau_families(kF, m_rel, fams, *tabs[lam_bare], tau_b=tb) for tb in tau_bs]
        t_bare = tau_families(kF, m_rel, fams, *tabs[lam_bare])
        g = {"tau_lines_ps": (t_lines * 1e12).tolist(),
             "mobility_lines_only_cm2Vs": (QE * t_lines / m * 1e4).tolist(),
             "Lambda_strict_e_per_nm": cross(t_lines),
             "Lambda_estimate_e_per_nm": [cross(t) for t in t_bg],
             "mobility_bare_lines_only_cm2Vs": float(QE * t_bare / m * 1e4),
             "mobility_bare_with_reference_cm2Vs": [float(QE * t / m * 1e4) for t in tb_bare],
             "mobility_all_reflected_lines_only_cm2Vs": None}
        out["geometries"][gname] = g
        print(label, gname, json.dumps({k: v for k, v in g.items() if not k.startswith(("tau_", "mobility_lines"))}),
              flush=True)
    out["Lambda_grid_e_per_nm"] = list(lams)
    return out


def main():
    d = M.dft()
    gan, bar, eps_c = S.setup(77.0, d)
    m_rel, eps_r = gan["me"], gan["eps"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    mob = sh["mobility"]
    n_s = mob["n2DEG_relaxed"] * 1e4                       # m^-2
    mu = mob["mu2DEG_relaxed"]
    L_A = sh["L_A_per_cm"] * 100.0                          # 1/m
    m = m_rel * M0
    kF = np.sqrt(2 * np.pi * n_s)
    vF = HBAR * kF / m
    total = QE / (m * mu * 1e-4)
    extra = [QE / m * (1 / (mu * 1e-4) - 1 / (mr * 1e-4)) for mr in mob["mu2DEG_pseudomorphic"]]
    lam_bare = abs(sh["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])

    # check: the Born reflection picture reproduces lines.rate_lines
    def R_born(kp, lam):
        return (m * lam * screened_transform(2 * kp, n_s, m_rel, eps_r) / (HBAR ** 2 * kp)) ** 2
    lam1 = QE / 1e-9
    born_here = rate(kF, vF, L_A, lambda kp: R_born(kp, lam1), nal=4000)
    born_lines = lines.rate_lines(n_s, lam1, L_A, m_rel, eps_r, nth=20000)

    x = np.linspace(-40e-9, 40e-9, 1601)
    V1 = real_space(n_s, m_rel, eps_r, x)                  # J per (C/m)
    rate_max = 8.0 / (3 * np.pi) * vF * L_A
    rows = []
    for lam_e in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.65, 3.5, 5.0):
        lam = lam_e * QE / 1e-9
        U = V1 * lam                                       # repulsive for a negative line
        r_ex = rate(kF, vF, L_A, lambda kp: reflection(kp, x, U, m_rel), nal=120)
        r_b = rate(kF, vF, L_A, lambda kp: R_born(kp, lam), nal=400)
        rows.append({"Lambda_e_per_nm": lam_e, "peak_eV": float(U.max() / QE),
                     "rate_born": float(r_b), "rate_exact": float(r_ex),
                     "mobility_born_lines_only": float(QE / (m * r_b) * 1e4),
                     "mobility_exact_lines_only": float(QE / (m * r_ex) * 1e4)})
        print(json.dumps(rows[-1]), flush=True)

    def crossing(target):
        lam = np.array([r["Lambda_e_per_nm"] for r in rows])
        rt = np.array([r["rate_exact"] for r in rows])
        if rt.max() < target:
            return None
        i = int(np.argmax(rt >= target))
        return float(np.interp(target, rt[i - 1:i + 1], lam[i - 1:i + 1])) if i > 0 else float(lam[0])
    out = {"description": __doc__.split("\n\n")[0], "n_s_cm2": n_s / 1e4, "mu_cm2Vs": mu,
           "L_A_per_cm": L_A / 100, "m_rel": m_rel, "eps_r": eps_r, "E_F_meV": HBAR ** 2 * kF ** 2 / (2 * m) / QE * 1e3,
           "born_check": {"rate_reflection_picture": born_here, "rate_lines_py": born_lines,
                          "relative_difference": born_here / born_lines - 1},
           "rate_measured_total": total, "rate_measured_extra": extra,
           "rate_max_all_reflected": rate_max,
           "mobility_max_all_reflected_cm2Vs": float(QE / (m * rate_max) * 1e4),
           "Lambda_bare_e_per_nm": lam_bare, "rows": rows,
           "Lambda_exact_strict_e_per_nm": crossing(total),
           "Lambda_exact_from_drop_e_per_nm": [crossing(e) for e in extra]}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    # exact limits for the three line geometries, Shen (77 K) and Elwaradi (300 K, 20 nm channel)
    lams = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.3, 2.65, 3.0, 4.0]
    out["shen_77K"] = bounds("Shen 77 K", n_s, mu, mob["mu2DEG_pseudomorphic"], L_A, m_rel, eps_r,
                             lam_bare, lams)
    b83 = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_83"]
    m83 = b83["mobility"]
    out["shen_77K_mu2_83"] = bounds("Shen 77 K, barrier mobility 83", m83["n2DEG_relaxed"] * 1e4,
                                    m83["mu2DEG_relaxed"], m83["mu2DEG_pseudomorphic"],
                                    b83["L_A_per_cm"] * 100.0, m_rel, eps_r, lam_bare, lams)
    g3 = M.algan(0.0, 300.0, d)
    el = json.load(open(os.path.join(ROOT, "results", "elwaradi_analysis.json")))["mobility_t20"]
    out["elwaradi_300K"] = {}
    for key, v in el.items():
        out["elwaradi_300K"][key] = bounds("Elwaradi " + key, 2.2e16, 310.0, [460.0], v["L_A_per_cm"] * 100.0,
                                           g3["me"], g3["eps"], abs(v["Lambda_bare_e_per_nm"]), lams)
    json.dump(out, open(os.path.join(ROOT, "results", "line_exact.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
