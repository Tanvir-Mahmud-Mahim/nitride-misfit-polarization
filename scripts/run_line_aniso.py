"""The strain of each misfit dislocation in anisotropic (hexagonal) elasticity, for the kinds of misfit
dislocation reported in nitrides, in the exact line scattering.

run_line_strain.py used isotropic elasticity and a pure edge dislocation with Burgers vector a in the
interface. This script removes both simplifications.

1. Anisotropic elasticity. The strain field of a straight dislocation in hexagonal GaN is computed with
   Stroh's method (src/nmp/stroh.py) from the measured elastic constants C11 = 390, C12 = 145,
   C13 = 106, C33 = 398, C44 = 105 GPa (Polian, Grimsditch and Grzegory, J. Appl. Phys. 79, 3343
   (1996)). Hexagonal elasticity is the same for every direction in the basal plane, so the line
   direction does not matter.
2. Kinds of dislocation. The Burgers vector b = (b_x, b_y, b_z) has an in-plane edge part b_x (the part
   that relieves misfit), a screw part b_y along the line and a part b_z along c.
   - "a, edge": b = (a, 0, 0), the case treated so far.
   - "a + c": b = (a, 0, +-c), the pyramidal dislocations reported at AlGaN/GaN (Floro et al.,
     J. Appl. Phys. 96, 7087 (2004)) and InGaN/GaN interfaces (Smalc-Koziorowska et al.,
     J. Microsc. (2023), doi:10.1111/jmi.13234): edge dislocations whose Burgers vector also has a
     part c along the c axis. The sign of the c part is taken at random from line to line (scattering
     rates averaged over both signs), or the same for all lines.
   - "60 degree" and "30 degree": basal dislocations b = a (sin t, cos t, 0) at angle t to the line
     (60 degree dislocations are those found at GaN/AlN by Yang et al., Phys. Chem. Chem. Phys. (2025),
     doi:10.1039/d4cp03069a). Only sin t of each line relieves misfit, so the line length per area is
     L_A / sin t and the bare-end charge per length is P_H a sin t.
   - "a + c, split": each a + c line split into two halves 2.4 nm apart, the average spacing measured at
     InGaN/GaN (Smalc-Koziorowska et al.), joined by a basal stacking fault. The fault is treated as a
     zinc-blende slab up to three atomic layers (0.78 nm) thick, whose polarization differs from the
     wurtzite one by our DFT value P_H - P_ZB (results/dft_polarization.json); its sign is taken at
     random.
   The screw part does not act on the electrons to first order: its strains eps_xy and eps_yz do not
   move the conduction band of a hexagonal crystal, and the polarization they cause, P_y = 2 e15 eps_yz,
   points along the line and so has no divergence. This is checked numerically below.
   The bare-end charge of a line is P . (t x b) per length (t the line direction), which counts only the
   in-plane edge part b_x; the c part of an a + c line adds no bare-end charge.
3. Deformation potentials of the conduction band: our DFT values (scripts/dft_defpot.py,
   results/dft_defpot.json; in the plane the converged estimate of scripts/dft_defpot_best.py) are the
   baseline, with the ends of their ranges and a band-gap-corrected set as cases; -8 eV for both (Jena and Mishra 2002), band-gap deformation potentials (Yan et al. 2014,
   which contain the valence band too) and none are kept as checks, not in the quoted range.
4. The piezoelectric potential with an anisotropic dielectric constant (eps_x in the plane, eps_z along
   c) decays as e^{-kappa |z - z'|} with kappa = |q| (eps_x / eps_z)^{1/2}:
       phi(q, z) = (1 / (2 eps_z kappa)) int dz' [-i q P_x + kappa sgn(z - z') P_z] e^{-kappa |z - z'|}.
   One case uses eps_x = 9.5 and eps_z = 10.4 (Barker and Ilegems, Phys. Rev. B 7, 743 (1973)) with the
   screening of the electron sheet done with (eps_x eps_z)^{1/2}; the others use 10.4 throughout, as
   before.

Checks: Stroh's field reproduces the isotropic field of Hirth and Lothe for nearly isotropic constants;
the Burgers circuit closes; the stress is in equilibrium; the shear stress on the glide plane equals the
closed form for an orthotropic crystal (Hirth and Lothe, Sec. 13-4); the Fourier transforms equal a
numerical FFT; a pure screw dislocation gives no potential; and with near-isotropic constants the
potential equals that of run_line_strain.py.

Outputs results/line_aniso.json.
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
from nmp import stroh  # noqa: E402
import run_line_nonlinear as NL  # noqa: E402
import run_line_strain as LS  # noqa: E402
import run_shen as S  # noqa: E402

ROOT = os.path.join(HERE, "..")
HBAR, M0, QE, EPS0, KB = NL.HBAR, NL.M0, NL.QE, NL.EPS0, NL.KB
POLIAN = (390e9, 145e9, 106e9, 398e9, 105e9)


def external_q(qs, disl, film, gan, a_cz, a_ct, eps_z, bfh, aniso=1.0, n_u=600):
    """c V(q) of the strain field (deformation and piezoelectric parts), complex, for q > 0, in electrons
    per metre (repelling positive); c = 2 eps_eff q / e^2 with eps_eff = eps_z * aniso, where
    aniso = (eps_x / eps_z)^{1/2} and kappa = aniso * q."""
    d, w = LS.fh_weights(bfh)
    eps_eff = eps_z * aniso * EPS0
    dfm = np.zeros(len(qs), complex)
    pz = np.zeros(len(qs), complex)
    for i, q in enumerate(qs):
        kap = aniso * q
        c = 2 * eps_eff * q / QE ** 2
        exx, ezz, exz, _, _ = disl.strain_q(q, -d)
        dfm[i] = c * np.trapezoid(w * (a_cz * ezz + a_ct * exx), d) * QE
        u = np.unique(np.concatenate([np.linspace(0, 1, 2001)[1:] * 0.02 / kap,
                                      np.geomspace(0.02 / kap, 60 / kap, n_u)]))
        exx, ezz, exz, _, _ = disl.strain_q(q, u)
        Pz_f = film["e31"] * exx + film["e33"] * ezz
        Px_f = 2 * film["e15"] * exz
        If = np.trapezoid((-1j * q * Px_f - kap * Pz_f) * np.exp(-kap * u), u)
        exx, ezz, exz, _, _ = disl.strain_q(q, -u)
        Pz_s = gan["e31"] * exx + gan["e33"] * ezz
        Px_s = 2 * gan["e15"] * exz
        phis = np.zeros(len(d), complex)
        for j, dj in enumerate(d):
            sg = np.where(u < dj, -1.0, 1.0)
            Is = np.trapezoid((-1j * q * Px_s + kap * sg * Pz_s) * np.exp(-kap * np.abs(u - dj)), u)
            phis[j] = (If * np.exp(-kap * dj) + Is) / (2 * eps_z * EPS0 * kap)
        pz[i] = c * (-QE) * np.trapezoid(w * phis, d)
    return dfm, pz


def solve(cV, qc, n_s, m_rel, eps_r, T, L=4e-6, N=2 ** 15):
    """Nonlinear Thomas-Fermi screening of a real potential given by complex c V(q) on q > 0
    (V(-q) = conj V(q)); as run_line_strain.solve otherwise."""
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
    re = np.interp(aq, qc, cV.real, left=cV.real[0])
    im = np.interp(aq, qc, cV.imag, left=0.0)
    cVq = re + 1j * np.sign(q) * im
    DT = D / (1 + np.exp(-EF / kT))
    c = 2 * eps * aq / QE ** 2
    src = cVq * np.exp(-1j * q * x[0]) * N / L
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


def rates(cV, qc, n_s, m_rel, eps_r, T, L_A):
    """Scattering rates of random lines at the energies of the thermal average, and E_F."""
    x, U, EF = solve(cV, qc, n_s, m_rel, eps_r, T)
    xs, Us = NL.window(x, U, EF)
    _, _, E, r = NL.thermal_tau(L_A, xs, Us, m_rel, EF, T, nE=25)
    return E, r, EF, float(np.max(U) / EF), float(np.min(U) / EF)


def mobility_from_rates(E, r, EF, m_rel, T):
    m = m_rel * M0
    kT = KB * T
    f = 1 / (1 + np.exp((E - EF) / kT))
    D = m / (np.pi * HBAR ** 2)
    n = D * kT * np.log1p(np.exp(EF / kT))
    tau = D * np.trapezoid(E * f * (1 - f) / kT / r, E) / n
    return QE * tau / m * 1e4


def core_charge_numeric(disl, film, gan, R=5e-9, n=20000):
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    x, z = R * np.cos(th), R * np.sin(th)
    exx, ezz, exz, _, _ = disl.strain(x, z)
    up = z > 0
    e31 = np.where(up, film["e31"], gan["e31"])
    e33 = np.where(up, film["e33"], gan["e33"])
    e15 = np.where(up, film["e15"], gan["e15"])
    Pz = e31 * exx + e33 * ezz
    Px = 2 * e15 * exz
    return -np.sum(Px * np.cos(th) + Pz * np.sin(th)) * R * (2 * np.pi / n) / QE


def main():
    d = M.dft()
    gan77, bar, eps_c = S.setup(77.0, d)
    m_rel, eps_r = gan77["me"], gan77["eps"]
    sh = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]["77K_mu2_0"]
    mob = sh["mobility"]
    n_s = mob["n2DEG_relaxed"] * 1e4
    L_A0 = sh["L_A_per_cm"] * 100.0
    mu = mob["mu2DEG_relaxed"]
    refs = mob["mu2DEG_pseudomorphic"]
    lam_bare0 = abs(sh["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
    bfh = lines.fang_howard_b(n_s, m_rel, eps_r)
    g = M.algan(0.0, 77.0, d)
    a = g["a"] * 1e-10
    c_lat = a * d["GaN"]["c"] / d["GaN"]["a"]                      # c from the DFT c/a ratio
    hse = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
    al = M.algan(0.22, 77.0, d)
    E15 = json.load(open(os.path.join(ROOT, "results", "dft_e15.json")))
    eG, eA = E15["GaN"]["e15_proper_Cm2"], E15["AlN"]["e15_proper_Cm2"]
    mG = np.sign(eG) * 3.1e-12 * E15["GaN"]["C44_GPa"] * 1e9
    mA = np.sign(eA) * 3.6e-12 * E15["AlN"]["C44_GPa"] * 1e9

    def mats(setname="PBEsol", e15="dft"):
        ef, eg = ((0.78 * eG + 0.22 * eA, eG) if e15 == "dft" else (0.78 * mG + 0.22 * mA, mG))
        if setname == "PBEsol":
            gs = {"e31": g["e31_prop"], "e33": g["e33"]}
            fs = {"e31": al["e31_prop"], "e33": al["e33"]}
        else:
            gs = {"e31": hse["GaN"]["e31_proper"], "e33": hse["GaN"]["e33"]}
            fs = {"e31": 0.78 * hse["GaN"]["e31_proper"] + 0.22 * hse["AlN"]["e31_proper"],
                  "e33": 0.78 * hse["GaN"]["e33"] + 0.22 * hse["AlN"]["e33"]}
        return dict(fs, e15=ef), dict(gs, e15=eg)

    PD = json.load(open(os.path.join(ROOT, "results", "dft_polarization.json")))["GaN"]
    dP_zb = PD["P_H"] - PD["zb"]["P_mod_Q"]                         # wurtzite minus zinc blende, C/m^2
    V = stroh.hex_voigt(*POLIAN)
    out = {"description": __doc__.split("\n\n")[0], "elastic_constants_GPa": [x / 1e9 for x in POLIAN],
           "a_nm": a * 1e9, "c_nm": c_lat * 1e9, "P_wz_minus_P_zb_Cm2": dP_zb,
           "n_s_cm2": n_s / 1e4, "L_A_per_cm": L_A0 / 100, "mu_cm2Vs": mu, "mu_ref_cm2Vs": refs,
           "bare_end_e_per_nm_edge_a": lam_bare0}

    # ---------------- checks
    chk = {}
    mu_i, nu_i = 100e9, 0.2
    lam_i = 2 * mu_i * nu_i / (1 - 2 * nu_i)
    Vi = stroh.hex_voigt((lam_i + 2 * mu_i) * (1 + 1e-6), lam_i, lam_i, lam_i + 2 * mu_i, mu_i)
    Di = stroh.Dislocation(Vi, (a, 0, 0))
    xx = np.array([1.3e-9, -0.7e-9, 2e-9, 0.4e-9])
    zz = np.array([0.9e-9, 1.1e-9, -1.5e-9, -0.3e-9])
    r4 = (xx ** 2 + zz ** 2) ** 2
    ref = (-a * zz * ((3 - 2 * nu_i) * xx ** 2 + (1 - 2 * nu_i) * zz ** 2) / (4 * np.pi * (1 - nu_i) * r4),
           a * zz * ((1 + 2 * nu_i) * xx ** 2 - (1 - 2 * nu_i) * zz ** 2) / (4 * np.pi * (1 - nu_i) * r4),
           a * xx * (xx ** 2 - zz ** 2) / (4 * np.pi * (1 - nu_i) * r4))
    s = Di.strain(xx, zz)
    chk["isotropic_limit_vs_Hirth_Lothe"] = float(max(np.max(np.abs(s[k] / ref[k] - 1)) for k in range(3)))
    th = np.linspace(0, 2 * np.pi, 20001)
    R = 1e-9
    worst = 0.0
    for bv in ((a, 0, 0), (0, a, 0), (0, 0, c_lat), (a, 0, c_lat)):
        D_ = stroh.Dislocation(V, bv)
        ux, uz = D_.grad_u(R * np.cos(th), R * np.sin(th))
        clos = np.trapezoid(ux * (-R * np.sin(th))[:, None] + uz * (R * np.cos(th))[:, None], th, axis=0)
        worst = max(worst, float(np.max(np.abs(np.abs(clos) - np.abs(np.array(bv))))) / a)
    chk["burgers_circuit_closure"] = worst
    worst = 0.0
    for bv in ((a, 0, 0), (0, 0, c_lat)):
        D_ = stroh.Dislocation(V, bv)
        h, x0, z0 = 1e-13, 0.8e-9, 0.6e-9
        sx = (D_.stress(x0 + h, z0, V) - D_.stress(x0 - h, z0, V)) / (2 * h)
        sz = (D_.stress(x0, z0 + h, V) - D_.stress(x0, z0 - h, V)) / (2 * h)
        sc = np.abs(D_.stress(x0, z0, V)).max() / 1e-9
        worst = max(worst, abs(sx[0] + sz[4]) / sc, abs(sx[4] + sz[2]) / sc)
    chk["equilibrium"] = float(worst)
    Kx = stroh.edge_energy_factor_orthotropic(POLIAN[0], POLIAN[2], POLIAN[3], POLIAN[4], "x")
    Kz = stroh.edge_energy_factor_orthotropic(POLIAN[0], POLIAN[2], POLIAN[3], POLIAN[4], "z")
    sxz = stroh.Dislocation(V, (a, 0, 0)).stress(1.7e-9, 1e-25, V)[4]
    szx = stroh.Dislocation(V, (0, 0, c_lat)).stress(1e-25, 1.7e-9, V)[4]
    chk["glide_plane_stress_vs_closed_form"] = float(max(abs(abs(sxz) / (Kx * a / (2 * np.pi * 1.7e-9)) - 1),
                                                         abs(abs(szx) / (Kz * c_lat / (2 * np.pi * 1.7e-9)) - 1)))
    chk["energy_factor_GPa"] = {"b_in_plane": Kx / 1e9, "b_along_c": Kz / 1e9}
    D_ = stroh.Dislocation(V, (a, 0, c_lat))
    zc, Nx, Lx = -3e-9, 2 ** 18, 40e-6
    xg = (np.arange(Nx) - Nx // 2) * (Lx / Nx)
    f = D_.strain(xg, zc)
    qg = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ph = np.exp(-1j * qg * xg[0]) * (Lx / Nx)
    worst = 0.0
    for qq in (1e8, 5e8, 1.5e9, -5e8):
        i = int(np.argmin(np.abs(qg - qq)))
        an = D_.strain_q(qg[i], zc)
        worst = max(worst, max(abs(np.fft.fft(f[k])[i] * ph[i] / an[k] - 1) for k in range(3)))
    chk["fourier_transform_vs_fft"] = float(worst)
    film, gan = mats()
    Dscrew = stroh.Dislocation(V, (0, a, 0))
    qtest = np.array([2e8, 8e8])
    dfm, pz = external_q(qtest, Dscrew, film, gan, -8.0, -8.0, eps_r, bfh)
    dfe, pze = external_q(qtest, stroh.Dislocation(V, (a, 0, 0)), film, gan, -8.0, -8.0, eps_r, bfh)
    chk["pure_screw_potential_relative_to_edge"] = float(np.max(np.abs(dfm + pz)) / np.max(np.abs(dfe + pze)))
    # near-isotropic constants (nu from C13/C33 as in run_line_strain) against the isotropic code
    nu0 = g["C13_over_C33"] / (1 + g["C13_over_C33"])
    mu0 = 100e9
    lam0 = 2 * mu0 * nu0 / (1 - 2 * nu0)
    Vn = stroh.hex_voigt((lam0 + 2 * mu0) * (1 + 1e-6), lam0, lam0, lam0 + 2 * mu0, mu0)
    dfm, pz = external_q(qtest, stroh.Dislocation(Vn, (a, 0, 0)), film, gan, -8.0, -8.0, eps_r, bfh)
    _, p_iso = LS.external_q(qtest, 0.0, a, nu0, film, gan, -8.0, -8.0, eps_r, bfh)
    chk["near_isotropic_vs_run_line_strain"] = float(max(
        np.max(np.abs(dfm.real / p_iso["deformation"] - 1)), np.max(np.abs(pz.real / p_iso["piezo"] - 1)),
        np.max(np.abs(dfm.imag)) / np.max(np.abs(dfm.real)), np.max(np.abs(pz.imag)) / np.max(np.abs(pz.real))))
    # the potential from the charge -div P itself (with the jump of P_z at the interface as a sheet)
    # against the integrated-by-parts form used in external_q, for an a + c line (complex P)
    D_ = stroh.Dislocation(V, (a, 0, c_lat))
    worst = 0.0
    for q in (2e8, 6e8, 1.5e9):
        dz = 3e-9
        u = np.geomspace(1e-13, 80 / q, 400001)
        ex_f, ez_f, xz_f, _, _ = D_.strain_q(q, u)
        ex_s, ez_s, xz_s, _, _ = D_.strain_q(q, -u)
        Pz_f = film["e31"] * ex_f + film["e33"] * ez_f
        Pz_s = gan["e31"] * ex_s + gan["e33"] * ez_s
        Px_f, Px_s = 2 * film["e15"] * xz_f, 2 * gan["e15"] * xz_s
        rho_f = -1j * q * Px_f - np.gradient(Pz_f, u)
        rho_s = -1j * q * Px_s + np.gradient(Pz_s, u)
        sheet = -(Pz_f[0] - Pz_s[0])
        eps = eps_r * EPS0
        phi_direct = (np.trapezoid(rho_f * np.exp(-q * (u + dz)), u)
                      + np.trapezoid(rho_s * np.exp(-q * np.abs(u - dz)), u) + sheet * np.exp(-q * dz)) / (2 * eps * q)
        If = np.trapezoid((-1j * q * Px_f - q * Pz_f) * np.exp(-q * (u + dz)), u)
        sg = np.where(u < dz, -1.0, 1.0)
        Is = np.trapezoid((-1j * q * Px_s + q * sg * Pz_s) * np.exp(-q * np.abs(u - dz)), u)
        phi_parts = (If + Is) / (2 * eps * q)
        worst = max(worst, abs(phi_direct / phi_parts - 1))
    chk["charge_vs_integrated_by_parts_a_plus_c"] = float(worst)
    out["checks"] = chk
    out["core_charge_e_per_nm"] = {
        "a_edge_anisotropic": core_charge_numeric(stroh.Dislocation(V, (a, 0, 0)), film, gan) / 1e9,
        "c_part_alone": core_charge_numeric(stroh.Dislocation(V, (0, 0, c_lat)), film, gan) / 1e9,
        "a_edge_isotropic_formula": LS.core_charge(a, nu0, film, gan) / 1e9}
    print(json.dumps(out, indent=1), flush=True)
    if os.environ.get("CHECKS_ONLY"):
        po = os.path.join(ROOT, "results", "line_aniso.json")
        if os.path.exists(po):                       # refresh the checks of an existing result file
            old = json.load(open(po))
            old["checks"], old["core_charge_e_per_nm"] = LS.rounded(out["checks"]), LS.rounded(out["core_charge_e_per_nm"])
            json.dump(old, open(po, "w"), indent=1)
        return

    qc = np.concatenate([[1e3], np.geomspace(3e4, 3.0e10, 140)])
    lams_f = [0.0, 0.08, 0.15, 0.21, 0.27, 0.32, 0.38, 0.49, 0.64, 0.83, 1.0]    # fraction of bare-end charge
    w_split, t_sf = 2.4e-9, 3 * c_lat / 2

    def configs(kind, cpar):
        """List of (Dislocation, weight, extra potential function or None) and the edge fraction."""
        if kind in ("a", "a+c random", "a+c same", "a+c split"):
            sint = 1.0
        else:
            sint = np.sin(np.radians({"60": 60.0, "30": 30.0}[kind]))
        if kind == "a":
            return [(stroh.Dislocation(cpar, (a, 0, 0)), 1.0, 0)], sint
        if kind == "a+c same":
            return [(stroh.Dislocation(cpar, (a, 0, c_lat)), 1.0, 0)], sint
        if kind == "a+c random":
            return [(stroh.Dislocation(cpar, (a, 0, s * c_lat)), 0.5, 0) for s in (1, -1)], sint
        if kind == "a+c split":
            return [(stroh.Dislocation(cpar, (a, 0, s * c_lat)), 0.25, sf) for s in (1, -1) for sf in (1, -1)], sint
        t = np.radians({"60": 60.0, "30": 30.0}[kind])
        return [(stroh.Dislocation(cpar, (a * np.sin(t), a * np.cos(t), 0)), 1.0, 0)], sint

    def scan(label, kind, setname="PBEsol", e15="dft", acz=-8.0, act=-8.0, aniso=1.0, b_sign=1,
             line_sign=+1, frac_list=lams_f, Vel=V, core=0.0):
        film, gan = mats(setname, e15)
        cf, sint = configs(kind, Vel)
        L_A = L_A0 / sint
        lam_bare = lam_bare0 * sint
        eps_use = eps_r * aniso
        bfh_use = bfh
        parts = []
        for D_, wt, sf in cf:
            if b_sign < 0:
                D_ = stroh.Dislocation(Vel, -np.array(stroh.ROT.T @ D_.bs))
            dfm, pz = external_q(qc, D_, film, gan, acz, act, eps_r, bfh_use, aniso)
            ext = dfm + pz
            Fline = (bfh_use / (bfh_use + aniso * qc)) ** 3
            split = np.cos(qc * w_split / 2) if kind == "a+c split" else np.ones(len(qc))
            dip = np.zeros(len(qc), complex)
            if sf:
                # stacking-fault ribbon: dipole layer of moment dP t per area, width w, at z = 0
                m_d = sf * dP_zb * t_sf
                c_ = 2 * eps_use * EPS0 * qc / QE ** 2
                W = 2 * np.sin(qc * w_split / 2) / qc
                d_, wgt = LS.fh_weights(bfh_use)
                phi = -(m_d / (2 * eps_r * EPS0)) * np.trapezoid(wgt[None, :] * np.exp(-aniso * qc[:, None] * d_[None, :]), d_, axis=1) * W
                dip = c_ * (-QE) * phi
            # core spread over a half-width `core` (a Peierls-Nabarro-like core: the Burgers vector and the
            # line charge spread along x with a Lorentzian profile, which multiplies every transform by
            # e^{-|q| core}); a check of the region within about 1 nm of the core, where linear
            # elasticity fails
            spread = np.exp(-qc * core)
            parts.append((wt, (ext * split + dip) * spread, Fline * split * spread))
        res = {"label": label, "kind": kind, "constants": setname, "e15": e15, "a_cz_eV": acz, "a_ct_eV": act,
               "eps_aniso_factor": aniso, "edge_fraction_sin_t": sint, "L_A_per_cm": L_A / 100,
               "bare_end_e_per_nm": lam_bare, "b_sign": b_sign,
               "line_sign": "repels" if line_sign > 0 else "attracts", "core_spread_nm": core * 1e9, "rows": []}
        for fr in frac_list:
            lam = fr * lam_bare
            rs = None
            ups, los = [], []
            for wt, ext, Fl in parts:
                cV = ext + line_sign * lam * 1e9 * Fl
                E, r, EF, up, lo = rates(cV, qc, n_s, m_rel, eps_use, 77.0, L_A)
                rs = wt * r if rs is None else rs + wt * r
                ups.append(up)
                los.append(lo)
            mob_l = mobility_from_rates(E, rs, EF, m_rel, 77.0)
            res["rows"].append({"fraction_of_bare": fr, "Lambda_abs_e_per_nm": lam, "mobility_lines_cm2Vs": mob_l,
                                "U_max_over_EF": max(ups), "U_min_over_EF": min(los)})
            print(label, fr, round(mob_l), round(max(ups), 2), round(min(los), 2), flush=True)
        fa = np.array([r["fraction_of_bare"] for r in res["rows"]])
        mu_l = np.array([r["mobility_lines_cm2Vs"] for r in res["rows"]])
        res["mobility_strain_only_cm2Vs"] = float(mu_l[0])

        def cross(target_inv):
            inv = 1 / mu_l
            for i in range(1, len(inv)):
                if (inv[i - 1] - target_inv) * (inv[i] - target_inv) <= 0 and inv[i] != inv[i - 1]:
                    return float(fa[i - 1] + (target_inv - inv[i - 1]) * (fa[i] - fa[i - 1]) / (inv[i] - inv[i - 1]))
            return None
        res["fraction_strict"] = cross(1 / mu)
        res["fraction_estimate"] = [cross(1 / mu - 1 / mr) for mr in refs]
        res["mobility_bare_with_reference_cm2Vs"] = [float(1 / (1 / mu_l[-1] + 1 / mr)) for mr in refs]
        return res

    # conduction-band deformation potentials: our DFT values (scripts/dft_defpot.py) are the baseline;
    # -8 eV for both (Jena and Mishra 2002, the earlier baseline), band-gap deformation potentials (Yan et
    # al. 2014, which include the valence band) and none are kept as checks
    DP = json.load(open(os.path.join(ROOT, "results", "dft_defpot.json")))
    az, azr = DP["a_cz"]["a_c_eV"], DP["a_cz"]["a_c_interface_shifted_eV"]
    # in the plane: the best estimate from the convergence runs (scripts/dft_defpot_best.py; thicker
    # layers, both signs of strain), with the ends of its range as cases
    pb = os.path.join(ROOT, "results", "dft_defpot_best.json")
    if os.path.exists(pb):
        BE = json.load(open(pb))
        at, atr = BE["a_ct"], BE["a_ct_range"]
    else:
        at = DP["a_ct"]["a_c_eV"]
        atr = [at, at]
    # band-gap correction of hybrid functionals (Yan et al. 2014: a_cz - D1 and a_ct - D2 change by
    # -1.61 and -0.80 eV from PBE to HSE), put entirely on the conduction band
    gcz, gct = az - 1.61, at - 0.80
    out["deformation_potentials_eV"] = {"dft_a_cz": az, "dft_a_ct": at, "dft_a_cz_range": azr,
                                        "dft_a_ct_range": atr,
                                        "gap_corrected_a_cz": gcz, "gap_corrected_a_ct": gct}
    B = {"acz": az, "act": at}
    cases = [("a, edge (anisotropic)", "a", dict(B)),
             ("a + c, c parts of random sign", "a+c random", dict(B)),
             ("a + c, c parts of one sign", "a+c same", dict(B)),
             ("a + c, split 2.4 nm with stacking fault", "a+c split", dict(B)),
             ("60 degree basal", "60", dict(B)),
             ("30 degree basal", "30", dict(B)),
             ("a + c, HSE piezo constants", "a+c random", dict(B, setname="HSE")),
             ("a + c, e15 from measured d15", "a+c random", dict(B, e15="meas")),
             ("a + c, a_cz at the low end", "a+c random", {"acz": max(azr), "act": at}),
             ("a + c, a_cz at the high end", "a+c random", {"acz": min(azr), "act": at}),
             ("a + c, gap-corrected deformation potentials", "a+c random", {"acz": gcz, "act": gct}),
             ("a, edge, gap-corrected deformation potentials", "a", {"acz": gcz, "act": gct}),
             ("a + c, a_ct at the low end", "a+c random", {"acz": az, "act": max(atr)}),
             ("a + c, a_ct at the high end", "a+c random", {"acz": az, "act": min(atr)}),
             ("a + c, anisotropic dielectric", "a+c random", dict(B, aniso=float(np.sqrt(9.5 / 10.4)))),
             ("a + c, C44 from our DFT", "a+c random",
              dict(B, Vel=stroh.hex_voigt(POLIAN[0], POLIAN[1], POLIAN[2], POLIAN[3], E15["GaN"]["C44_GPa"] * 1e9))),
             # cores spread over 0.3 nm (compact) and 1 nm (generous); 2 nm as a check
             ("a + c, core spread over 0.3 nm", "a+c random", dict(B, core=0.3e-9)),
             ("a + c, core spread over 1 nm", "a+c random", dict(B, core=1e-9)),
             ("a, edge, core spread over 0.3 nm", "a", dict(B, core=0.3e-9)),
             ("a, edge, core spread over 1 nm", "a", dict(B, core=1e-9)),
             ("60 degree basal, core spread over 1 nm", "60", dict(B, core=1e-9)),
             ("30 degree basal, core spread over 1 nm", "30", dict(B, core=1e-9)),
             ("check: a + c, core spread over 2 nm", "a+c random", dict(B, core=2e-9)),
             ("check: a + c, -8 eV for both", "a+c random", {"acz": -8.0, "act": -8.0}),
             ("check: a, edge, -8 eV for both", "a", {"acz": -8.0, "act": -8.0}),
             ("check: a + c, band-gap deformation potentials", "a+c random", {"acz": -6.07, "act": -8.88}),
             ("check: a + c, no deformation potential", "a+c random", {"acz": 0.0, "act": 0.0})]
    prev = {}
    po = os.path.join(ROOT, "results", "line_aniso.json")
    if os.environ.get("REUSE") and os.path.exists(po):     # reuse finished cases with the same settings
        old = json.load(open(po))
        prev = {c["label"]: c for c in old.get("shen_77K", []) + old.get("compressed_sign_test", [])}
        pp = os.path.join(ROOT, "results", "line_aniso_partial.json")
        if os.path.exists(pp):                             # cases finished by an interrupted run
            prev.update({c["label"]: c for c in json.load(open(pp)).get("shen_77K", [])})
        # results of version 1.17.0 (baseline -8 eV) under their new names, relabelled
        for new_l, old_l in (("a + c, core spread over 1 nm", "check: a + c, core spread over 1 nm"),
                             ("a, edge, core spread over 1 nm", "check: a, edge, core spread over 1 nm"),
                             ("check: a + c, -8 eV for both", "a + c, c parts of random sign"),
                             ("check: a, edge, -8 eV for both", "a, edge (anisotropic)"),
                             ("check: a + c, band-gap deformation potentials", "a + c, gap deformation potentials"),
                             ("check: a + c, no deformation potential", "a + c, no deformation potential")):
            if old_l in prev and new_l not in prev:
                prev[new_l] = dict(prev[old_l], label=new_l)

    def same(res, kind, kw):
        return (res["kind"] == kind and abs(res["a_cz_eV"] - kw["acz"]) < 1e-4
                and abs(res["a_ct_eV"] - kw["act"]) < 1e-4 and res["constants"] == kw.get("setname", "PBEsol")
                and res["e15"] == kw.get("e15", "dft") and abs(res["eps_aniso_factor"] - kw.get("aniso", 1.0)) < 1e-6
                and abs(res.get("core_spread_nm", 0.0) - kw.get("core", 0.0) * 1e9) < 1e-6)
    out["shen_77K"] = []
    for label, kind, kw in cases:
        if label in prev and same(prev[label], kind, kw):
            res = prev[label]
        else:
            res = scan(label, kind, **kw)
        out["shen_77K"].append(res)
        print(label, json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
        json.dump(LS.rounded(out), open(os.path.join(ROOT, "results", "line_aniso_partial.json"), "w"), indent=1)
    # compressed layer (GaN on AlN-like strain sign): bound charge attracts, trapped electrons repel
    out["compressed_sign_test"] = []
    comp = [(kind, dict(B), "") for kind in ("a", "a+c random")] + [("a+c random", dict(B, core=1e-9), ", core 1 nm")]
    for kind, kw, tag in comp:
        for sgn in (-1, +1):
            lab = "compressed, %s, lines %s%s" % (kind, "attract" if sgn < 0 else "repel", tag)
            if lab in prev and same(prev[lab], kind, kw):
                res = prev[lab]
            else:
                res = scan(lab, kind, b_sign=-1, line_sign=sgn, frac_list=[0.0, 0.11, 0.24, 0.32, 0.49], **kw)
            out["compressed_sign_test"].append(res)
    json.dump(LS.rounded(out), open(os.path.join(ROOT, "results", "line_aniso.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
