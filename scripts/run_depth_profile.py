"""Which part of the relaxed Shen barrier do the electrons feel?

Grazing-incidence X-rays on the relaxed Shen sample (Tan et al., J. Alloys Compd. 397, 231 (2005); the
sample of Shen et al., same layers, 2DEG of about 6.5e12 cm^-2 and 1147 cm^2/Vs at 77 K) found the
in-plane lattice constant of the barrier changing with depth: near the AlGaN value close to the
surface, closer to the GaN value deeper down, where the signal also includes the GaN below. The X-ray
map of Shen et al. gives one average relaxation, R = 0.78. So far the model assumed the same relaxation
everywhere.

The doped barrier of the relaxed sample is not depleted: in the model it holds free electrons from a few
nanometers above the interface up to the surface depletion. These electrons screen everything above
them, so the 2DEG should feel only the relaxation, and the dislocations, within the first few
nanometers. This script tests that with the Schroedinger-Poisson model of run_shen.py, splitting the
barrier at a height h into a lower part relaxed by R1 (dislocations at the interface) and an upper part
relaxed by R2 (extra dislocations at height h, carrying the same charge per length):

  1. where the free electrons of the barrier start (fit B of run_shen_uncertainty.py, phi_B = 0.5 eV);
  2. the 2DEG density when R2 changes at fixed R1, and when R1 changes at fixed R2 (h = 20 nm);
  3. the relaxation near the interface that the measured density needs with bare ends (the most charge
     the H recipe gives) and with neutral lines (the ZB recipe);
  4. fit B repeated with the relaxation near the interface R1 = 0.6, 0.9 and 1.0 in place of 0.78;
  5. the contrast with an undoped barrier, as in the series of Hiroki et al. (python3
     run_depth_profile.py undoped adds this part to the existing results). With no free electrons in
     the barrier and the surface Fermi level pinned, a charge at height z above the interface takes
     (t - z) / t of its compensation from the 2DEG; summed over the polarization steps and the
     dislocations of any profile R(z), this is the thickness average of R(z), which the X-ray map
     measures. An 85 nm undoped Al0.22Ga0.78N barrier relaxed by 0.3 (or 0.1) in its lower and 0.7
     (or 0.9) in its upper half should then hold nearly the 2DEG of one relaxed by 0.5 throughout.
     (Relaxation that falls with height would need dislocations of the opposite sign higher up and
     is not considered.)
  6. the same screening with the donors 20 or 60 meV deep instead of fully ionized, as at 77 K some
     electrons sit on donors (python3 run_depth_profile.py donors adds this part).

Why the relaxation next to the interface equals the X-ray average when misfit dislocations at the
interface do the relaxing: along any line parallel to the interface, the in-plane lattice spacing
averaged over the line follows from the slip crossed between that line and the far substrate, which
is the sum of the Burgers vectors of the dislocations below it. Above a layer of interface
dislocations it is the same at every height, whatever the elastic constants or the free surface
(a Burgers-circuit argument, Hirth and Lothe, Theory of Dislocations, 1982). Only defects inside the
barrier, or cracks, can make the relaxation change with height.

Outputs results/depth_profile.json.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import labplan  # noqa: E402
import run_shen as S  # noqa: E402
from nmp import materials as M, polarization as PZ, sp1d  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE = 1.602176634e-19
T, PHI, R_SIGMA = 77.0, 0.5, 0.05


def structure(t, gan, bar, eps_c, R1, R2, h, Lam, dsig, dz=0.1, Nd=S.ND):
    """Barrier relaxed by R1 from the interface to height h above the spacer, by R2 above it."""
    lamx = Lam + bar["P_H"] * bar["a"] * 1e-10        # actual minus the bare-end charge, as in run_shen.py
    LA1 = PZ.misfit_line_density(R1, eps_c, bar["a"])
    LA2 = PZ.misfit_line_density(R2 - R1, eps_c, bar["a"])
    P1, P2 = M.strained_P(bar, (1 - R1) * eps_c), M.strained_P(bar, (1 - R2) * eps_c)
    Ec, Ev = bar["dEc"], bar["dEc"] - bar["Eg"]
    L = [sp1d.Layer("GaN", S.GAN_T, gan["eps"], 0.0, -gan["Eg"], gan["me"], 1.0, gan["P_H"]),
         sp1d.Layer("spacer", S.SPACER, bar["eps"], Ec, Ev, bar["me"], 1.0, P1)]
    sheets = {0: dsig + lamx * LA1}
    if h < t:
        L.append(sp1d.Layer("nAlGaN low", h, bar["eps"], Ec, Ev, bar["me"], 1.0, P1, Nd=Nd, Ed=S.ED))
        L.append(sp1d.Layer("nAlGaN high", t - h, bar["eps"], Ec, Ev, bar["me"], 1.0, P2, Nd=Nd, Ed=S.ED))
        sheets[2] = lamx * LA2
    else:
        L.append(sp1d.Layer("nAlGaN", t, bar["eps"], Ec, Ev, bar["me"], 1.0, P1, Nd=Nd, Ed=S.ED))
    return sp1d.Structure(L, phi_B=PHI, dz=dz, T=T, extra_sheets=sheets,
                          quantum_window=(S.GAN_T - S.QW_BELOW, S.GAN_T + S.QW_ABOVE), n_states=40,
                          classical_outside=True, holes=False)


def ns(t, gan, bar, eps_c, R1, R2, h, Lam, dsig, Nd=S.ND):
    st = structure(t, gan, bar, eps_c, R1, R2, h, Lam, dsig, Nd=Nd)
    r = st.solve()
    if not r["converged"]:
        raise RuntimeError("not converged")
    return S.two_deg(st, r)[0] / 1e13, st, r


def free_start(st, r, t):
    """Height above the interface (nm) where the barrier electrons reach half the donor density."""
    z = r["z"] - S.GAN_T
    n = r["n_classical"] / 1e6
    m = (z > 0) & (z < S.SPACER + t)
    idx = np.where(n[m] > 0.5 * S.ND)[0]
    return float(z[m][idx[0]]) if len(idx) else None


def main():
    d = M.dft()
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    gan, bar, eps_c = S.setup(T, d)
    U = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"][str(PHI)]["fit_B"]
    dsig = U["values"]["dsig_1e12cm2"] * 1e12 * 1e4 * QE
    lam_fit = U["values"]["Lambda_e_per_nm"] * QE * 1e9
    lam_bare = -bar["P_H"] * bar["a"] * 1e-10
    ts = data["thickness_nm"]
    n_meas = data["ns_77K_1e13cm2"][ts.index(100)]
    out = {"description": __doc__.split("\n\n")[0], "n_measured_1e13": n_meas, "R_xray": S.R_RELAXED}
    # 1. where the free electrons of the barrier start
    starts = {}
    for name, t, R, lam in (("strained, 50 nm", 50, 0.0, 0.0), ("relaxed, 100 nm, fitted charge", 100, 0.78, lam_fit),
                            ("relaxed, neutral lines", 100, 0.78, 0.0), ("relaxed, bare ends", 100, 0.78, lam_bare)):
        n1, st, r = ns(t, gan, bar, eps_c, R, R, t, lam, dsig)
        starts[name] = {"n2DEG_1e13": n1, "free_electrons_from_nm": free_start(st, r, t)}
    out["free_electrons_start"] = starts
    # 2. sensitivity to the relaxation above and below h = 20 nm (above the spacer)
    h = 20.0
    base = ns(100, gan, bar, eps_c, 0.78, 0.78, 100, lam_fit, dsig)[0]
    upper = {R2: ns(100, gan, bar, eps_c, 0.78, R2, h, lam_fit, dsig)[0] - base for R2 in (0.4, 1.0)}
    lower = {R1: ns(100, gan, bar, eps_c, R1, 0.78, h, lam_fit, dsig)[0] - base for R1 in (0.6, 0.9)}
    unif = {R: ns(100, gan, bar, eps_c, R, R, 100, lam_fit, dsig)[0] - base for R in (0.6, 0.9)}
    out["split_height_nm"] = h
    out["change_with_upper_relaxation_1e13"] = {str(k): v for k, v in upper.items()}
    out["change_with_lower_relaxation_1e13"] = {str(k): v for k, v in lower.items()}
    out["change_with_uniform_relaxation_1e13"] = {str(k): v for k, v in unif.items()}
    # share of a change of the relaxation that the 2DEG feels when it happens above h rather than below
    out["upper_over_lower_sensitivity"] = abs(upper[1.0] / 0.22) / abs(lower[0.9] / 0.12)
    # 3. relaxation near the interface that the measured density needs
    need = {}
    for name, lam in (("bare ends", lam_bare), ("neutral lines", 0.0)):
        g = lambda R: ns(100, gan, bar, eps_c, R, R, 100, lam, dsig)[0] - n_meas
        need[name] = {"n_at_R1_1e13": g(1.0) + n_meas}
        need[name]["R_needed"] = brentq(g, 0.3, 1.0, xtol=1e-4) if g(1.0) < 0 < g(0.3) else None
    out["relaxation_needed_near_interface"] = need
    # 4. fit B with the relaxation near the interface in place of the X-ray average
    ns_all = np.array(data["ns_77K_1e13cm2"]) * 10.0
    use = [i for i, t in enumerate(ts) if t != 75]
    y = ns_all[use]
    lam_bulk = lam_bare / QE * 1e-9
    theta0 = np.array([U["values"]["dsig_1e12cm2"], U["values"]["Lambda_e_per_nm"]])
    fits = []
    for R1 in (0.6, 0.78, 0.9, 1.0):
        x = np.array([[ts[i], R1 if ts[i] == S.T_RELAXED else 0.0] for i in use])

        def f(theta, xx):
            ds, lam = theta[0] * 1e12 * 1e4 * QE, theta[1] * QE * 1e9
            return np.array([S.model(t, T, PHI, gan, bar, eps_c, R=R, Lam=lam, dsig=ds)[0] / 1e12 for t, R in xx])
        model = labplan.Model("Shen 77 K, relaxation near the interface", f, ("dsig_1e12cm2", "Lambda_e_per_nm"),
                              "run_depth_profile.py")
        A = labplan.fit(model, x, y, theta0)
        s = float(np.sqrt(((y - f(A.theta, x)) ** 2).sum() / (len(y) - 2)))
        B = labplan.fit_xy(model, x, y, A.theta, sigmas=s,
                           x_sigmas=np.array([[0.0, R_SIGMA if R > 0 else 0.0] for _, R in x]))
        p = labplan.propagate(lambda th: np.array([th[1] / lam_bulk]), B.theta, B.cov)
        fr, sg = float(np.ravel(p["value"])[0]), float(np.ravel(p["sigma"])[0])
        fits.append({"R_near_interface": R1, "fraction_of_bare": fr, "sigma": sg,
                     "bare_ends_sigma_away": (1 - fr) / sg})
        print(json.dumps(fits[-1]), flush=True)
    out["fits"] = fits
    # check: R1 = 0.78 reproduces fit B
    out["check_vs_uncertainty_fit"] = abs(fits[1]["fraction_of_bare"] - U["fraction_of_bulk"])
    print(json.dumps({k: v for k, v in out.items() if k != "fits"}, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "depth_profile.json"), "w"), indent=1)


def undoped():
    """Part 5: an undoped 85 nm barrier feels the thickness average of the relaxation."""
    d = M.dft()
    gan, bar, eps_c = S.setup(T, d)
    path = os.path.join(ROOT, "results", "depth_profile.json")
    out = json.load(open(path))
    lam = out_lam = -0.32 * bar["P_H"] * bar["a"] * 1e-10       # about the Shen estimate
    t = 85.0
    rows = {}
    for name, R1, R2 in (("uniform 0.5", 0.5, 0.5), ("0.3 below, 0.7 above", 0.3, 0.7),
                         ("0.1 below, 0.9 above", 0.1, 0.9), ("strained", 0.0, 0.0)):
        rows[name] = ns(t, gan, bar, eps_c, R1, R2, t / 2 - S.SPACER, lam, 0.0, Nd=0.0)[0]
    out["undoped_85nm"] = {"n2DEG_1e13": rows, "Lambda_e_per_nm": out_lam / QE * 1e-9,
                           "largest_difference_over_relaxation_change": max(
                               abs(rows[k] - rows["uniform 0.5"]) for k in ("0.3 below, 0.7 above", "0.1 below, 0.9 above"))
                           / abs(rows["uniform 0.5"] - rows["strained"])}
    print(json.dumps(out["undoped_85nm"], indent=1))
    json.dump(out, open(path, "w"), indent=1)


def donors():
    """Part 6: frozen-out donors at 77 K, donors 20 or 60 meV deep."""
    d = M.dft()
    gan, bar, eps_c = S.setup(T, d)
    path = os.path.join(ROOT, "results", "depth_profile.json")
    out = json.load(open(path))
    U = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))["phi"][str(PHI)]["fit_B"]
    dsig = U["values"]["dsig_1e12cm2"] * 1e12 * 1e4 * QE
    lam = U["values"]["Lambda_e_per_nm"] * QE * 1e9
    rows = {}
    for ed in (0.02, 0.06):
        S.ED = ed
        n0, st, r = ns(100, gan, bar, eps_c, 0.78, 0.78, 100, lam, dsig)
        z = r["z"] - S.GAN_T
        ion = np.asarray(r["Nd_ionized"], float)
        ion = ion / 1e6 if ion.max() > 1e21 else ion            # m^-3 to cm^-3 if needed
        m = (z > S.SPACER) & (z < S.SPACER + 100)
        idx = np.where(ion[m] < 0.5 * S.ND)[0]
        up = ns(100, gan, bar, eps_c, 0.78, 1.0, 20.0, lam, dsig)[0] - n0
        lo = ns(100, gan, bar, eps_c, 0.9, 0.78, 20.0, lam, dsig)[0] - n0
        rows[str(ed)] = {"n2DEG_1e13": n0, "neutral_donors_from_nm": float(z[m][idx[0]]) if len(idx) else None,
                         "upper_over_lower_sensitivity": abs(up / 0.22) / abs(lo / 0.12)}
    S.ED = None
    out["donor_depth_check"] = rows
    print(json.dumps(rows, indent=1))
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:] == ["undoped"]:
        undoped()
    elif sys.argv[1:] == ["donors"]:
        donors()
    else:
        main()
