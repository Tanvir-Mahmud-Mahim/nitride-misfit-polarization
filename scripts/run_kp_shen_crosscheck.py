"""Cross-check of the Shen analysis with a separately written solver.

kpenvelope (T. M. Mahim, https://github.com/TaN-MM-Org/kpenvelope) contains
its own Schroedinger-Poisson solver for electrons (kpenvelope.electrons) and
its own interface-charge code with misfit lines (kpenvelope.interfaces).
They solve the same physics as src/nmp/sp1d.py and src/nmp/polarization.py
but are written separately. This script repeats the main 77 K analysis of
run_shen.py with kpenvelope: the same stack (GaN, 3 nm Al0.22Ga0.78N spacer,
doped Al0.22Ga0.78N with 1.26e18 cm^-3 donors, free surface), the same surface
barrier (0.5 eV), quantum window and grid, one calibration sheet fitted to
the four strained samples, and then the line charge that reproduces the
measured density of the relaxed sample (R = 0.78), for the PBEsol and the
HSE constants. No parallel conduction (mu2 = 0), as in the main case.

Outputs results/kp_shen_crosscheck.json, with the values of
results/shen_analysis.json for comparison.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

import kpenvelope as kp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
X, SPACER, ND_NM3, T = 0.22, 3.0, 1.26e-3, 77.0
GAN_T, QW_BELOW, QW_ABOVE, PHI = 80.0, 40.0, 4.0, 0.5
R_RELAXED, T_RELAXED = 0.78, 100.0


def sheet(t, gan, bar, R=0.0, lam=0.0, dsig=0.0):
    layers = [kp.StackLayer(gan, GAN_T),
              kp.StackLayer(bar, SPACER, relaxation=R, name="spacer"),
              kp.StackLayer(bar, t, donors=ND_NM3, name="nAlGaN")]
    r = kp.solve_electrons(layers, PHI, temperature_K=T, line_charge={0: lam} if R > 0 else None,
                           extra_sheet={0: dsig}, dz=0.1,
                           quantum_window=(GAN_T - QW_BELOW, GAN_T + QW_ABOVE), n_states=40,
                           classical_outside=True)
    if not r.converged:
        raise RuntimeError("not converged")
    return r.sheet_quantum_cm2, r.sheet_classical_cm2


def run(pol):
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    ts = data["thickness_nm"]
    ns = np.array(data["ns_77K_1e13cm2"]) * 1e13
    gan = kp.algan(0.0, T, polarization=pol)
    bar = kp.algan(X, T, polarization=pol)
    strained = [i for i, t in enumerate(ts) if t <= 65.0]

    def cost(ds):
        return sum(np.log(sheet(ts[i], gan, bar, dsig=ds)[0] / ns[i]) for i in strained)
    ds = brentq(cost, -0.03, 0.03, xtol=1e-7)            # e per nm^2
    rms = float(np.sqrt(np.mean([np.log(sheet(ts[i], gan, bar, dsig=ds)[0] / ns[i]) ** 2
                                 for i in strained])))
    i100 = ts.index(T_RELAXED)
    lims = kp.line_charge_limits(bar, (gan.a - bar.a) / bar.a)
    pred = {k: sheet(T_RELAXED, gan, bar, R=R_RELAXED, lam=v, dsig=ds)[0] for k, v in lims.items()}
    lam = brentq(lambda L: sheet(T_RELAXED, gan, bar, R=R_RELAXED, lam=L, dsig=ds)[0] - ns[i100],
                 -8.0, 4.0, xtol=1e-4)
    out = {"dsig_cm2": ds * 1e14, "rms_log_misfit": rms, "line_charge_limits_e_per_nm": lims,
           "predictions_t100_cm2": pred, "Lambda_fit_e_per_nm": lam}
    print(pol, json.dumps(out), flush=True)
    return out


def code_overlap():
    """Share of the longer code lines (over 25 characters) of this repository's
    solver and interface-charge code that also appear in kpenvelope."""
    import kpenvelope.electrons as ke
    import kpenvelope.interfaces as ki
    out = {}
    for mine, theirs in (("src/nmp/sp1d.py", ke.__file__), ("src/nmp/polarization.py", ki.__file__)):
        a = {l.strip() for l in open(os.path.join(ROOT, mine)) if len(l.strip()) > 25}
        b = {l.strip() for l in open(theirs) if len(l.strip()) > 25}
        out[mine] = {"lines": len(a), "shared": len(a & b)}
    return out


def main():
    base = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))
    b = base["baseline"]["77K_mu2_0"]
    sens = base["sensitivity"].get("77K_mu2_0/constants_Dreyer2016_HSE", {})
    out = {"description": __doc__.split("\n\n")[0], "kpenvelope_version": kp.__version__,
           "code_overlap": code_overlap(),
           "PBEsol": run("pbesol-mahim2026"), "HSE": run("hse-dreyer2016"),
           "this_repository": {
               "PBEsol": {"Lambda_fit_e_per_nm": b["Lambda_fit_e_per_nm"], "dsig_cm2": b["dsig_cm2"],
                          "rms_log_misfit": b["rms_log_misfit_pseudomorphic"],
                          "predictions_t100_cm2": {k: v["n2DEG_model"] for k, v in b["predictions_t100"].items()}},
               "HSE": {"Lambda_fit_e_per_nm": sens.get("Lambda_fit_e_per_nm")}}}
    json.dump(out, open(os.path.join(ROOT, "results", "kp_shen_crosscheck.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
