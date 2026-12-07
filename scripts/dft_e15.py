"""Shear piezoelectric constant e15 (proper, relaxed ions) and shear stiffness C44 of wurtzite GaN and
AlN from Berry-phase DFT (pw.x, PBEsol), with the settings of dft_polarization.py.

Why: the strain field of a misfit dislocation polarizes the crystal through e31, e33 and e15
(scripts/run_line_strain.py). The first two were computed before; e15 was not, and the measured
shear coefficients d15 give only its size, so it was the largest uncertainty of the mobility estimate.

Method. The relaxed wurtzite cell (a1 along x, c along z, metal face up) is given a symmetric shear
eps_xz = eta (cell vectors v -> v + eta (v_z x + v_x z)), eta = +-0.005, and the ions are relaxed at
fixed cell. Berry phases along all three reciprocal directions give the reduced polarization p_alpha
(the fraction of the lattice vector R_alpha). The proper piezoelectric response is the change of the
reduced polarization mapped with the unstrained cell (Vanderbilt, J. Phys. Chem. Solids 61, 147
(2000)):
    dP_i / d eta = (e / Omega_0) sum_alpha R0_alpha,i  dp_alpha / d eta,
and e15 = (1/2) dP_x / d eta, because P_x = e15 * 2 eps_xz in Voigt notation. Symmetry checks: the
shear must not change P_y (dp_2 = 0 within noise) and, to first order, not P_z (e35 = 0 in 6mm).
C44 = (1/2) d sigma_xz / d eta from the stress of the relaxed strained cells (Voigt: sigma_5 = C44 eps_5,
eps_5 = 2 eta). Cross-check: d15 = e15 / C44 against the measured shear coefficients of Muensit,
Goldys and Guy, Appl. Phys. Lett. 75, 3965 (1999): 3.1 +- 0.2 pm/V (GaN), 3.6 +- 0.2 pm/V (AlN),
which give the size only.

Outputs results/dft_e15.json; runs in dft/runs/e15_<material>.
"""

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from nmp import qe  # noqa: E402

ECUT = {"ecutwfc": 70.0, "ecutrho": 560.0}
KSCF = (6, 6, 4)
CAT = {"AlN": "Al", "GaN": "Ga"}
ETA = 0.005
KBERRY = {1: (10, 6, 4), 2: (6, 10, 4), 3: (6, 6, 10)}


def wz(name, u):
    return [(CAT[name] if s == "M" else "N", x) for s, x in qe.wurtzite_positions(u)]


def sheared(cell, eta):
    F = np.eye(3)
    F[0, 2] += eta
    F[2, 0] += eta
    return cell @ F.T


def total_phase(out):
    s = open(out).read()
    m = re.findall(r"TOTAL PHASE:\s+(-?\d+\.\d+)", s)
    if not m:
        raise RuntimeError("no TOTAL PHASE in " + out)
    return float(m[-1])


def final_stress_kbar(out):
    s = open(out).read()
    blocks = re.findall(r"total\s+stress.*?\n((?:\s+-?\d+\.\d+){6}\s*\n(?:\s+-?\d+\.\d+){6}\s*\n(?:\s+-?\d+\.\d+){6})", s)
    rows = [[float(x) for x in l.split()] for l in blocks[-1].strip().split("\n")]
    return np.array([r[3:6] for r in rows])


def run_strain(name, a, c, u, eta, base):
    d = os.path.join(base, "eta_%+.4f" % eta)
    os.makedirs(d, exist_ok=True)
    cell = sheared(qe.hex_cell(a, c), eta)
    nb = 18 if name == "GaN" else 8                      # occupied bands
    rin, rout = os.path.join(d, "relax.in"), os.path.join(d, "relax.out")
    qe.write_input(rin, "relax", None, cell, wz(name, u), KSCF, prefix="r", params=ECUT,
                   extra_system="  occupations='fixed'\n", extra_ions="  ion_dynamics='bfgs'\n")
    if not qe.done(rout):
        qe.run(rin, rout)
    _, frac = qe.final_structure(rout)
    stress = final_stress_kbar(rout)
    phases = {}
    for g in (1, 2, 3):
        dg = os.path.join(d, "g%d" % g)
        os.makedirs(dg, exist_ok=True)
        si, so = os.path.join(dg, "scf.in"), os.path.join(dg, "scf.out")
        bi, bo = os.path.join(dg, "berry.in"), os.path.join(dg, "berry.out")
        qe.write_input(si, "scf", None, cell, frac, KSCF, prefix="p", params=ECUT,
                       extra_system="  occupations='fixed'\n  nbnd=%d\n" % (nb + 4))
        if not qe.done(so):
            qe.run(si, so)
        qe.write_input(bi, "nscf", None, cell, frac, KBERRY[g], prefix="p", params=ECUT,
                       extra_control="  lberry=.true.\n  gdir=%d\n  nppstr=10\n" % g,
                       extra_system="  occupations='fixed'\n")
        if not qe.done(bo):
            qe.run(bi, bo, pools=1)
        phases[g] = total_phase(bo)
    return {"eta": eta, "reduced_phases": phases, "stress_kbar": stress.tolist(), "frac": frac}


def main():
    bulk = json.load(open(os.path.join(qe.ROOT, "results", "dft_bulk.json")))
    out = {"description": __doc__.split("\n\n")[0], "eta": ETA}
    for name in ("GaN", "AlN"):
        b = bulk[name + "_ecut70"]
        a, c, u = b["a"], b["c"], b["u"]
        base = os.path.join(qe.RUNS, "e15_" + name)
        rp = run_strain(name, a, c, u, +ETA, base)
        rm = run_strain(name, a, c, u, -ETA, base)
        R0 = qe.hex_cell(a, c) * 1e-10
        omega = abs(np.linalg.det(R0))
        dp = np.array([rp["reduced_phases"][g] - rm["reduced_phases"][g] for g in (1, 2, 3)])
        dp = dp - np.round(dp)                                   # phases are defined modulo 1
        dP = qe.E_CHARGE / omega * (R0.T @ dp) / (2 * ETA)       # dP_i / d eta, C/m^2
        e15 = 0.5 * dP[0]
        sp, sm = np.array(rp["stress_kbar"]), np.array(rm["stress_kbar"])
        # QE prints the stress with the sign of a pressure-like quantity; C44 from its magnitude
        dsig = (sp[0, 2] - sm[0, 2]) / (2 * ETA) * 1e8          # Pa per unit eta
        C44 = 0.5 * abs(dsig)
        out[name] = {"a": a, "c": c, "u": u, "plus": rp, "minus": rm, "dp": dp.tolist(),
                     "dP_deta_Cm2": dP.tolist(), "e15_proper_Cm2": float(e15),
                     "check_dPy_deta_Cm2": float(dP[1]), "check_dPz_deta_Cm2": float(dP[2]),
                     "stress_sign_xz_plus": float(np.sign(sp[0, 2])),
                     "C44_GPa": float(C44 / 1e9), "d15_pm_per_V": float(abs(e15) / C44 * 1e12)}
        print(name, json.dumps({k: v for k, v in out[name].items() if k not in ("plus", "minus")}), flush=True)
    out["measured_d15_pm_per_V"] = {"GaN": "3.1 +- 0.2", "AlN": "3.6 +- 0.2",
                                    "source": "Muensit, Goldys and Guy, Appl. Phys. Lett. 75, 3965 (1999)"}
    json.dump(out, open(os.path.join(qe.ROOT, "results", "dft_e15.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
