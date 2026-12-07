"""The strain field of each misfit dislocation, added to its charge, in the exact line scattering.

So far each line was treated as a charge Lambda per length at the interface. A misfit dislocation
also strains the crystal around it, and the strain acts on the electrons in two ways:

1. Deformation potential. Stretching or squeezing GaN moves its conduction band,
   dE_c = a_cz eps_zz + a_ct eps_xx (eps_yy = 0 along the line).
2. Piezoelectric charge. The strain polarizes the crystal, P_z = e31 eps_xx + e33 eps_zz and
   P_x = 2 e15 eps_xz, and the charge -div P acts on the electrons. Over long distances this charge
   adds up to the relaxation term of Eq. (2) of the Letter, (e31 - e33 C13/C33) b per dislocation, so it
   is not new charge; what is new is that it is not spread evenly, and the uneven part scatters.

The dislocation is a pure edge dislocation at the interface (z = 0), line along y, Burgers vector b
along x, extra half plane in the film (z > 0) for a stretched film (b > 0) and in the GaN below for a
compressed one (b < 0); isotropic elasticity with Poisson ratio nu, in an infinite medium (no free
surface, which only changes the field on the scale of the film thickness). Its strains (Hirth and
Lothe), Fourier transformed along x at depth z (s = |q z|), are

    eps_xx = -b sgn(z) e^-s [1/2 - s / (4 (1 - nu))]
    eps_zz =  b sgn(z) e^-s [nu / (2 (1 - nu)) - s / (4 (1 - nu))]
    eps_xz = -i b sgn(q) e^-s (1 - s) / (4 (1 - nu)).

The potential of the piezoelectric charge at depth z follows from
    phi(q, z) = (1 / 2 eps) int dz' [-i sgn(q) P_x(q, z') + sgn(z - z') P_z(q, z')] e^-|q||z - z'|,
which is Poisson's equation with the charge -div P integrated by parts. Both potentials are averaged
over the Fang-Howard electron profile in the GaN, added to the line charge, screened nonlinearly as in
run_line_nonlinear.py and used in the exact (transfer-matrix) reflection.

Checks: the charge left at the core, b [2 e15 - 3 e31 - e33 + 4 nu (e31 + e33)] / (16 (nu - 1)) from
each half space (flux of P through a circle around the core), equals a direct numerical integration;
the potential computed from the charge -div P itself, with the jump of P_z at the interface as a
sheet, equals the integrated-by-parts form; a pure line charge written as a step in P_z gives its
known potential. In this infinite-medium model the strain far from the core (beyond the film
thickness) differs from that of a real film, so only wave numbers above about 1/(100 nm) are
trusted; they are the ones that scatter.

Outputs results/line_strain.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from nmp import lines  # noqa: E402
import run_line_nonlinear as NL  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
HBAR, M0, QE, EPS0, KB = NL.HBAR, NL.M0, NL.QE, NL.EPS0, NL.KB


def strains_q(q, z, b, nu):
    """Fourier transforms (along x) of eps_xx, eps_zz (real) and eps_xz (imaginary part) at depth z."""
    s = np.abs(q) * np.abs(z)
    e = np.exp(-s)
    sz = np.sign(z)
    exx = -b * sz * e * (0.5 - s / (4 * (1 - nu)))
    ezz = b * sz * e * (nu / (2 * (1 - nu)) - s / (4 * (1 - nu)))
    exz_im = -b * np.sign(q) * e * (1 - s) / (4 * (1 - nu))
    return exx, ezz, exz_im


def fh_weights(bfh, nd=400):
    d = np.linspace(0, 40 / bfh, nd + 1)[1:]
    w = 0.5 * bfh ** 3 * d ** 2 * np.exp(-bfh * d)
    w = w / np.trapezoid(w, d)
    return d, w


def external_q(qs, lam_e, b, nu, film, gan, a_cz, a_ct, eps_r, bfh, nu_grid=600):
    """c V_ext(q) in electrons per metre (repelling positive), for |q| > 0, on the grid qs (1/m):
    the line charge (form factor F), the deformation potential and the piezoelectric potential of the
    strain field, all averaged over the electron profile; c = 2 eps |q| / e^2."""
    eps = eps_r * EPS0
    d, w = fh_weights(bfh)
    out = np.zeros(len(qs))
    parts = {"line": np.zeros(len(qs)), "deformation": np.zeros(len(qs)), "piezo": np.zeros(len(qs))}
    for i, q in enumerate(qs):
        F = (bfh / (bfh + q)) ** 3
        c = 2 * eps * q / QE ** 2
        line = lam_e * 1e9 * F
        exx, ezz, _ = strains_q(q, -d, b, nu)                     # electrons in the GaN (z = -d)
        Vdef = np.trapezoid(w * (a_cz * ezz + a_ct * exx), d) * QE
        # piezoelectric potential at each electron depth; source depths u > 0 in the film and the GaN
        u = np.concatenate([np.linspace(0, 1, 2001)[1:] * (1 / q) * 0.02,
                            np.geomspace(0.02 / q, 60 / q, nu_grid)])
        u = np.unique(u)
        phis = np.zeros(len(d))
        # film, z' = +u: z - z' < 0 for every electron
        exx, ezz, exz = strains_q(q, u, b, nu)
        Pz_f = film["e31"] * exx + film["e33"] * ezz
        Px_f = 2 * film["e15"] * exz                               # imaginary part of P_x
        # -i sgn(q) * (i Px_im) = sgn(q) Px_im ; q > 0 here
        If = np.trapezoid((Px_f - Pz_f) * np.exp(-q * u), u)
        # GaN, z' = -u
        exx, ezz, exz = strains_q(q, -u, b, nu)
        Pz_s = gan["e31"] * exx + gan["e33"] * ezz
        Px_s = 2 * gan["e15"] * exz
        for j, dj in enumerate(d):
            sg = np.where(u < dj, -1.0, 1.0)                       # sgn(z - z') with z = -dj, z' = -u
            Is = np.trapezoid((Px_s + sg * Pz_s) * np.exp(-q * np.abs(u - dj)), u)
            phis[j] = (If * np.exp(-q * dj) + Is) / (2 * eps)
        Upz = -QE * np.trapezoid(w * phis, d)
        parts["line"][i] = line
        parts["deformation"][i] = c * Vdef
        parts["piezo"][i] = c * Upz
        out[i] = line + c * (Vdef + Upz)
    return out, parts


def core_charge(b, nu, film, gan):
    """Charge per length left at the core (Burgers-circuit flux of P), electrons per metre."""
    def half(e):
        return b * (2 * e["e15"] - 3 * e["e31"] - e["e33"] + 4 * nu * (e["e31"] + e["e33"])) / (16 * (nu - 1))
    return (half(film) + half(gan)) / QE


def core_charge_numeric(b, nu, film, gan, R=5e-9, n=20000):
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    x, z = R * np.cos(th), R * np.sin(th)
    r4 = (x ** 2 + z ** 2) ** 2
    exx = -b * z * ((3 - 2 * nu) * x ** 2 + (1 - 2 * nu) * z ** 2) / (4 * np.pi * (1 - nu) * r4)
    ezz = b * z * ((1 + 2 * nu) * x ** 2 - (1 - 2 * nu) * z ** 2) / (4 * np.pi * (1 - nu) * r4)
    exz = b * x * (x ** 2 - z ** 2) / (4 * np.pi * (1 - nu) * r4)
    e31 = np.where(z > 0, film["e31"], gan["e31"])
    e33 = np.where(z > 0, film["e33"], gan["e33"])
    e15 = np.where(z > 0, film["e15"], gan["e15"])
    Pz = e31 * exx + e33 * ezz
    Px = 2 * e15 * exz
    return -np.sum(Px * np.cos(th) + Pz * np.sin(th)) * R * (2 * np.pi / n) / QE


def solve(cV_coarse, q_coarse, n_s, m_rel, eps_r, T, L=4e-6, N=2 ** 15):
    """Nonlinear Thomas-Fermi screening (as run_line_nonlinear.solve_potential) of a general
    external potential given as c V_ext(|q|) on a coarse grid."""
    eps = eps_r * EPS0
    m = m_rel * M0
    D = m / (np.pi * HBAR ** 2)
    kT = KB * T
    y = n_s / (D * kT)
    EF = kT * (y + np.log1p(-np.exp(-y)))
    x = (np.arange(N) - N // 2) * (L / N)
    q = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    F, G = NL.form_factors(q, n_s, m_rel, eps_r)
    aq = np.abs(q)
    cV = np.interp(aq, q_coarse, cV_coarse, left=cV_coarse[0])
    DT = D / (1 + np.exp(-EF / kT))
    c = 2 * eps * aq / QE ** 2
    src = cV * np.exp(-1j * q * x[0]) * N / L
    n0 = NL.density(0.0, EF, kT, D)
    Cx = np.zeros(N)
    for it in range(6000):
        Uq = (src + G * np.fft.fft(Cx)) / (c + G * DT)
        U = np.real(np.fft.ifft(Uq))
        Cnew = NL.density(U, EF, kT, D) - n0 + DT * U
        err = np.max(np.abs(Cnew - Cx)) / n_s
        Cx = Cx + 0.3 * (Cnew - Cx)
        if err < 1e-10:
            break
    return x, U, EF


def mobility(cV, qc, n_s, m_rel, eps_r, T, L_A, thermal=True):
    x, U, EF = solve(cV, qc, n_s, m_rel, eps_r, T)
    xs, Us = NL.window(x, U, EF)
    m = m_rel * M0
    if thermal:
        t = NL.thermal_tau(L_A, xs, Us, m_rel, EF, T, nE=25)[0]
    else:
        kF = np.sqrt(2 * m * EF) / HBAR
        t = 1 / NL.tau_random([kF], [HBAR * kF / m], L_A, xs, Us, m_rel)[0]
    return QE * t / m * 1e4, float(np.max(U) / EF), float(np.min(U) / EF)


def main():
    d = M.dft()
    gan77, bar, eps_c = S.setup(77.0, d)
    m_rel, eps_r = gan77["me"], gan77["eps"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    mob = sh["mobility"]
    n_s = mob["n2DEG_relaxed"] * 1e4
    L_A = sh["L_A_per_cm"] * 100.0
    mu = mob["mu2DEG_relaxed"]
    refs = mob["mu2DEG_pseudomorphic"]
    lam_bare = abs(sh["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
    bfh = lines.fang_howard_b(n_s, m_rel, eps_r)
    g = M.algan(0.0, 77.0, d)
    a = M.algan(0.22, 77.0, d)
    b0 = g["a"] * 1e-10                                            # Burgers vector a of GaN
    nu0 = g["C13_over_C33"] / (1 + g["C13_over_C33"])              # nu/(1-nu) = C13/C33
    hse = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
    sets = {
        "PBEsol": ({"e31": g["e31_prop"], "e33": g["e33"]}, {"e31": a["e31_prop"], "e33": a["e33"]}),
        "HSE": ({"e31": hse["GaN"]["e31_proper"], "e33": hse["GaN"]["e33"]},
                {"e31": 0.78 * hse["GaN"]["e31_proper"] + 0.22 * hse["AlN"]["e31_proper"],
                 "e33": 0.78 * hse["GaN"]["e33"] + 0.22 * hse["AlN"]["e33"]}),
    }
    out = {"description": __doc__.split("\n\n")[0], "b_nm": b0 * 1e9, "nu_from_C13_C33": nu0,
           "n_s_cm2": n_s / 1e4, "L_A_per_cm": L_A / 100, "mu_cm2Vs": mu, "mu_ref_cm2Vs": refs}

    def mats(setname, e15):
        """e15 is one number for both layers, or (film, GaN)."""
        gs, fs = sets[setname]
        ef, eg = (e15, e15) if np.isscalar(e15) else e15
        return dict(fs, e15=ef), dict(gs, e15=eg)

    # e15 from our own DFT (scripts/dft_e15.py), and from the measured d15 times our C44 (sign from DFT)
    E = json.load(open(os.path.join(ROOT, "results", "dft_e15.json")))
    eG, eA = E["GaN"]["e15_proper_Cm2"], E["AlN"]["e15_proper_Cm2"]
    e15_dft = (0.78 * eG + 0.22 * eA, eG)
    mG = np.sign(eG) * 3.1e-12 * E["GaN"]["C44_GPa"] * 1e9
    mA = np.sign(eA) * 3.6e-12 * E["AlN"]["C44_GPa"] * 1e9
    e15_meas = (0.78 * mG + 0.22 * mA, mG)
    out["e15_used"] = {"dft_film_gan": list(e15_dft), "from_measured_d15_film_gan": list(e15_meas)}

    # ---- checks
    film, gan = mats("PBEsol", -0.3)
    out["check_core_charge"] = {"formula_e_per_nm": core_charge(b0, nu0, film, gan) / 1e9,
                                "numeric_e_per_nm": core_charge_numeric(b0, nu0, film, gan) / 1e9}
    # integration by parts: the same potential from the charge rho = -i q P_x - dP_z/dz' (with the jump
    # of P_z at z' = 0 as a sheet), phi = (1 / 2 eps |q|) int rho e^-|q||z - z'| dz'
    eps = eps_r * EPS0
    worst = 0.0
    for q in (2e8, 6e8, 1.5e9):
        dz = 3e-9
        u = np.geomspace(1e-13, 80 / q, 400001)
        ex_f, ez_f, xz_f = strains_q(q, u, b0, nu0)
        ex_s, ez_s, xz_s = strains_q(q, -u, b0, nu0)
        Pz_f = film["e31"] * ex_f + film["e33"] * ez_f
        Pz_s = gan["e31"] * ex_s + gan["e33"] * ez_s
        # rho(q, z') = -i q (i Px_im) - dPz/dz' = q Px_im - dPz/dz'
        rho_f = q * 2 * film["e15"] * xz_f - np.gradient(Pz_f, u)
        rho_s = q * 2 * gan["e15"] * xz_s + np.gradient(Pz_s, u)          # d/dz' = -d/du below
        sheet = -(Pz_f[0] - Pz_s[0])
        phi_direct = (np.trapezoid(rho_f * np.exp(-q * (u + dz)), u)
                      + np.trapezoid(rho_s * np.exp(-q * np.abs(u - dz)), u) + sheet * np.exp(-q * dz)) / (2 * eps * q)
        If = np.trapezoid((2 * film["e15"] * xz_f - Pz_f) * np.exp(-q * (u + dz)), u)
        sg = np.where(u < dz, -1.0, 1.0)
        Is = np.trapezoid((2 * gan["e15"] * xz_s + sg * Pz_s) * np.exp(-q * np.abs(u - dz)), u)
        phi_parts = (If + Is) / (2 * eps)
        worst = max(worst, abs(phi_direct / phi_parts - 1))
    out["check_integration_by_parts"] = worst
    # a pure line charge written as P_z = -lambda H(z') delta(x) gives lambda e^-|q| d / (2 eps |q|)
    lam = 1e9 * QE
    q, dz = 5e8, 2e-9
    u = np.geomspace(1e-14, 80 / q, 200001)
    phi_line = np.trapezoid(-(-lam) * np.exp(-q * (u + dz)), u) / (2 * eps)   # film side, sgn = -1
    out["check_line_charge"] = phi_line / (lam * np.exp(-q * dz) / (2 * eps * q)) - 1
    # the analytic Fourier transforms of the strains against a numerical FFT of the real-space field
    zc, Nx, Lx = -3e-9, 2 ** 18, 40e-6
    xg = (np.arange(Nx) - Nx // 2) * (Lx / Nx)
    r4 = (xg ** 2 + zc ** 2) ** 2
    fields = (-b0 * zc * ((3 - 2 * nu0) * xg ** 2 + (1 - 2 * nu0) * zc ** 2) / (4 * np.pi * (1 - nu0) * r4),
              b0 * zc * ((1 + 2 * nu0) * xg ** 2 - (1 - 2 * nu0) * zc ** 2) / (4 * np.pi * (1 - nu0) * r4),
              b0 * xg * (xg ** 2 - zc ** 2) / (4 * np.pi * (1 - nu0) * r4))
    qg = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ph = np.exp(-1j * qg * xg[0]) * (Lx / Nx)
    FT = [np.fft.fft(f) * ph for f in fields]
    worst = 0.0
    for qq in (1e8, 5e8, 1.5e9):
        i = int(np.argmin(np.abs(qg - qq)))
        an = strains_q(qg[i], zc, b0, nu0)
        worst = max(worst, abs(FT[0][i].real / an[0] - 1), abs(FT[1][i].real / an[1] - 1),
                    abs(FT[2][i].imag / an[2] - 1))
    out["check_strain_fourier_transforms"] = worst
    print(json.dumps(out, indent=1), flush=True)
    if os.environ.get("CHECKS_ONLY"):
        return

    # coarse |q| grid on which V_ext is computed
    qc = np.concatenate([[1e3], np.geomspace(3e4, 3.0e10, 140)])
    lams = [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0, 1.3, 1.7, 2.2, 2.65]

    def scan(label, setname, e15, nu, a_cz, a_ct, b, sign_line, thermal=True, lam_list=lams):
        film, gan = mats(setname, e15)
        res = {"label": label, "constants": setname, "e15_film_gan": [film["e15"], gan["e15"]], "nu": nu, "a_cz_eV": a_cz, "a_ct_eV": a_ct,
               "b_sign": int(np.sign(b)), "line_sign": "repels" if sign_line > 0 else "attracts",
               "core_charge_e_per_nm": core_charge(b, nu, film, gan) / 1e9, "rows": []}
        _, p0 = external_q(qc, 0.0, b, nu, film, gan, a_cz, a_ct, eps_r, bfh)
        for lam in lam_list:
            cV = p0["deformation"] + p0["piezo"] + sign_line * lam * 1e9 * (bfh / (bfh + qc)) ** 3
            mob_l, up, lo = mobility(cV, qc, n_s, m_rel, eps_r, 77.0, L_A, thermal)
            res["rows"].append({"Lambda_abs_e_per_nm": lam, "mobility_lines_cm2Vs": mob_l,
                                "U_max_over_EF": up, "U_min_over_EF": lo})
            print(label, lam, round(mob_l), round(up, 2), round(lo, 2), flush=True)
        lam_a = np.array([r["Lambda_abs_e_per_nm"] for r in res["rows"]])
        mu_l = np.array([r["mobility_lines_cm2Vs"] for r in res["rows"]])
        res["mobility_strain_only_cm2Vs"] = float(mu_l[0])

        def cross(target_inv):
            inv = 1 / mu_l
            for i in range(1, len(inv)):
                if (inv[i - 1] - target_inv) * (inv[i] - target_inv) <= 0 and inv[i] != inv[i - 1]:
                    return float(lam_a[i - 1] + (target_inv - inv[i - 1]) * (lam_a[i] - lam_a[i - 1]) / (inv[i] - inv[i - 1]))
            return None
        res["Lambda_strict_e_per_nm"] = cross(1 / mu)
        res["Lambda_estimate_e_per_nm"] = [cross(1 / mu - 1 / mr) for mr in refs]
        ib = int(np.argmin(np.abs(lam_a - lam_bare)))
        res["mobility_bare_with_reference_cm2Vs"] = [float(1 / (1 / mu_l[ib] + 1 / mr)) for mr in refs]
        return res

    # baseline and one change at a time; stretched film (Shen), lines repel (Lambda < 0)
    # baseline: e15 from DFT; one change at a time; the last three rows are sensitivity checks that are
    # not part of the quoted range (e15 = 0 was the earlier baseline before e15 was computed)
    cases = [("baseline", "PBEsol", e15_dft, nu0, -8.0, -8.0),
             ("HSE piezo constants", "HSE", e15_dft, nu0, -8.0, -8.0),
             ("e15 from measured d15", "PBEsol", e15_meas, nu0, -8.0, -8.0),
             ("nu = 0.3", "PBEsol", e15_dft, 0.3, -8.0, -8.0),
             ("gap deformation potentials", "PBEsol", e15_dft, nu0, -6.07, -8.88),
             ("no deformation potential", "PBEsol", e15_dft, nu0, 0.0, 0.0),
             ("check: e15 = 0", "PBEsol", 0.0, nu0, -8.0, -8.0),
             ("check: e15 of opposite sign", "PBEsol", (-e15_dft[0], -e15_dft[1]), nu0, -8.0, -8.0),
             ("no strain field", "PBEsol", 0.0, nu0, 0.0, 0.0)]
    out["shen_77K"] = []
    for label, st, e15, nu, acz, act in cases:
        if label == "no strain field":
            res = scan(label, st, 0.0, nu, 0.0, 0.0, 1e-30, +1)
        else:
            res = scan(label, st, e15, nu, acz, act, b0, +1)
        out["shen_77K"].append(res)
        print(label, json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    # sign test with the strain field: compressed layer (b < 0), bound charge attracts, trapped repels
    out["compressed_sign_test"] = []
    for sgn in (-1, +1):
        res = scan("compressed, lines " + ("attract" if sgn < 0 else "repel"), "PBEsol", e15_dft, nu0, -8.0, -8.0,
                   -b0, sgn, lam_list=[0.0, 0.3, 0.64, 0.84, 1.3])
        out["compressed_sign_test"].append(res)
    json.dump(rounded(out), open(os.path.join(ROOT, "results", "line_strain.json"), "w"), indent=1)


def rounded(v):
    """Floats to six significant digits for a compact result file."""
    if isinstance(v, float):
        return float("%.6g" % v)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    return v


if __name__ == "__main__":
    main()
