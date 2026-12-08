"""Absolute deformation potentials of the conduction band of GaN from DFT (pw.x, PBEsol).

Why: the strain around a misfit dislocation moves the conduction band by dE_c = a_cz eps_zz +
a_ct (eps_xx + eps_yy). Published values are band-gap deformation potentials (the conduction band
minus the valence band, e.g. Yan et al., Phys. Rev. B 90, 125118 (2014)) or rough estimates; the
electrons in the sheet feel the shift of the conduction band alone, which needs an absolute reference.
For the a + c misfit dislocations of AlGaN/GaN the mobility estimate of the line charge depends on it
(scripts/run_line_aniso.py).

Method (Van de Walle and Martin, Phys. Rev. B 39, 1871 (1989)). A superlattice of strained and
unstrained GaN, coherent across the interface, aligns the average electrostatic potential of the two;
bulk cells give the band edge relative to that average in each strain state. Then
    dE_c = [E_c - V](strained bulk) - [E_c - V](bulk) + [V(strained) - V(unstrained)](superlattice).
- a_ct: uniaxial strain eps_xx = +delta in the plane; superlattice stacked along x (the interface
  contains c, so the polarization is parallel to it and no field arises). The shift for uniaxial
  in-plane strain is a_ct eps_xx.
- a_cz: uniaxial strain eps_zz = +-delta along c (in-plane lattice fixed); superlattice stacked along
  c. The strained region has a different piezoelectric polarization, so the two regions carry
  opposite fields; the average potential of each region is fitted by a straight line in its central
  part and the offset is taken at the interface. The interface is placed midway between the last
  cation plane of one region and the first of the other; moving it by a quarter of a bilayer either way
  gives the quoted spread.
Ions are relaxed at fixed cell in every bulk cell; in the superlattices each region keeps the relaxed
positions of its bulk cell (one self-consistent run, as the cost of relaxing 24 to 48 atoms is high;
the interface is between two strain states of the same crystal). V is the planar average of
the electrostatic potential (pp.x, plot_num = 11), macroscopically averaged over one period of each region (the strained period in the strained one). delta = 0.02; the deformation potential is (dE_c(+delta) - dE_c(-delta)) / (2 delta)
(along x one sign by default; XBOTH=1 adds the other). The in-plane line-up converges slowly with the
thickness of the layers (NX) and depends on the k mesh (KXX); scripts/dft_defpot_best.py combines the
convergence runs (CHEAP=1, results/dft_defpot_convergence.json) into the value used.
The same is done for the top of the valence band (average of the three highest states at Gamma), which
gives band-gap deformation potentials to compare with published DFT values for the same kind of
functional.

Settings: ecutwfc 40 Ry, ecutrho 320 Ry (the alignment of the potential converges quickly), lattice
constants of results/dft_bulk.json (ecut 60), k meshes as in the code. Outputs results/dft_defpot.json;
runs in dft/runs/defpot.
"""

import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from nmp import qe  # noqa: E402

DELTA = 0.02
P = {"ecutwfc": 40.0, "ecutrho": 320.0, "conv_thr": 1e-8}
# convergence study with the thickness of the layers (CHEAP=1): lower cutoff and fewer k points,
# checked against the production settings at the thicknesses computed with both
CHEAP = bool(os.environ.get("CHEAP"))
# k mesh of the in-plane superlattice, e.g. KXX=2,3,4 (convergence check; default (1, 2, 3))
KXX = os.environ.get("KXX", "")
if CHEAP:
    P = {"ecutwfc": 30.0, "ecutrho": 240.0, "conv_thr": 1e-8}
NOCC_PER_GAN = 9                     # Ga 3d10 4s2 4p1 + N 2s2 2p3 = 18 electrons = 9 bands per GaN
RY = 13.605693122994
PRE = "LD_PRELOAD=%s " % qe.SHIM if os.path.exists(qe.SHIM) else ""


def ortho_frac(u):
    """8-atom orthorhombic wurtzite cell (a, a sqrt3, c), cation at z = 0, metal face up."""
    m = [(0.0, 1 / 3, 0.0), (0.5, 5 / 6, 0.0), (0.5, 1 / 6, 0.5), (0.0, 2 / 3, 0.5)]
    return [("Ga", p) for p in m] + [("N", (x, y, z + u)) for x, y, z in m]


def hex_frac(u):
    return [("Ga" if s == "M" else "N", x) for s, x in qe.wurtzite_positions(u)]


def wrap(frac):
    return [(s, tuple(float(v % 1.0) for v in x)) for s, x in frac]


def relax(d, cell, frac, k, nb_extra=8, extra=""):
    os.makedirs(d, exist_ok=True)
    nocc = NOCC_PER_GAN * sum(1 for s, _ in frac if s == "Ga")
    rin, rout = os.path.join(d, "relax.in"), os.path.join(d, "relax.out")
    qe.write_input(rin, "relax", None, cell, wrap(frac), k, prefix="r", params=P,
                   extra_control="  verbosity='high'\n" + extra,
                   extra_system="  occupations='fixed'\n  nbnd=%d\n" % (nocc + nb_extra),
                   extra_ions="  ion_dynamics='bfgs'\n")
    if not qe.done(rout):
        qe.run(rin, rout)
    return rout, nocc


def scf(d, cell, frac, k):
    """Superlattice: one scf with the ions of each region at the relaxed positions of its bulk cell."""
    os.makedirs(d, exist_ok=True)
    nocc = NOCC_PER_GAN * sum(1 for s, _ in frac if s == "Ga")
    si, so = os.path.join(d, "scf.in"), os.path.join(d, "scf.out")
    qe.write_input(si, "scf", None, cell, wrap(frac), k, prefix="r", params=P,
                   extra_system="  occupations='fixed'\n  nbnd=%d\n" % (nocc + 4),
                   extra_electrons="  mixing_beta=0.3\n  mixing_mode='local-TF'\n")
    if not qe.done(so):
        qe.run(si, so)
    return so


def potential_cube(d, prefix="r"):
    cube = os.path.join(d, "pot.cube")
    if not os.path.exists(cube):
        open(os.path.join(d, "pp.in"), "w").write(
            "&inputpp\n  prefix='%s'\n  outdir='./tmp'\n  filplot='pot.dat'\n  plot_num=11\n/\n"
            "&plot\n  iflag=3\n  output_format=6\n  fileout='pot.cube'\n/\n" % prefix)
        subprocess.run(PRE + "pp.x -in pp.in > pp.out 2>&1", shell=True, cwd=d, check=True)
    with open(cube) as f:
        lines = f.readlines()
    nat = int(lines[2].split()[0])
    n = [int(lines[3 + i].split()[0]) for i in range(3)]
    vals = np.array(" ".join(lines[6 + nat:]).split(), float)
    return vals.reshape(n) * RY                      # Ry -> eV (potential energy of an electron)


def gamma_edges(out, nocc):
    """CBM and VBM (mean of the three highest occupied states) at Gamma from a verbose run."""
    s = open(out).read()
    blocks = re.findall(r"k =(.{21})\s*\(\s*\d+ PWs\)\s+bands \(ev\):\s+(.*?)(?:\n\s*\n\s*occupation|\n\n\s+k =|\n\n\s+highest)", s, re.S)
    last = []
    for kk, body in blocks:
        kv = [float(kk[i:i + 7]) for i in (0, 7, 14)]
        if sum(abs(x) for x in kv) < 1e-6:
            last = np.array(body.split(), float)
    if not len(last):
        raise RuntimeError("no Gamma eigenvalues in " + out)
    return float(last[nocc]), float(np.mean(last[nocc - 3:nocc])), float(last[nocc - 1])


def bulk_state(base, kind, delta, a, c, u):
    d = os.path.join(base, "bulk_%s_%+.3f" % (kind, delta))
    if kind == "zz":
        cell = qe.hex_cell(a, c * (1 + delta))
        out, nocc = relax(d, cell, hex_frac(u), (8, 8, 6))
    else:
        cell = np.diag([a * (1 + delta), a * np.sqrt(3), c])
        out, nocc = relax(d, cell, ortho_frac(u), (8, 5, 6))
    ec, ev_mean, ev_top = gamma_edges(out, nocc)
    V = potential_cube(d)
    _, frac = qe.final_structure(out)
    return {"E_c_minus_V": ec - V.mean(), "E_v_minus_V": ev_mean - V.mean(), "E_vtop_minus_V": ev_top - V.mean(),
            "frac": frac, "gap": ec - ev_top}


def macro(z, v, period):
    """Average v(z) (periodic, uniform grid) over a window of exactly one period (Fourier filter
    sinc(q period / 2), so the window need not be a whole number of grid steps)."""
    n = len(v)
    q = 2 * np.pi * np.fft.fftfreq(n, d=(z[1] - z[0]))
    return np.real(np.fft.ifft(np.fft.fft(v) * np.sinc(q * period / (2 * np.pi))))


def superlattice(base, kind, delta, a, c, bulk_strained, bulk_ref, nA, nB):
    if kind == "zz":
        d = os.path.join(base, "sl_zz_%+.3f" % delta + ("" if nA == 3 else "_n%d" % nA))
    else:
        d = os.path.join(base, "sl_xx_%+.3f_n%d" % (delta, nA) + ("_k" + KXX.replace(",", "") if KXX else ""))
    if kind == "zz":
        cA, cB = c * (1 + delta), c
        L = nA * cA + nB * cB
        cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, L]])
        frac, planes = [], []
        z0 = 0.0
        for i in range(nA + nB):
            ci = cA if i < nA else cB
            src = bulk_strained["frac"] if i < nA else bulk_ref["frac"]
            for s, (x, y, z) in src:
                frac.append((s, (x, y, (z0 + z * ci) / L)))
            planes.append(z0)
            z0 += ci
        k = (4, 4, 1) if CHEAP else (5, 5, 1)
        axis, per = 2, cB
    else:
        aA, aB = a * (1 + delta), a
        L = nA * aA + nB * aB
        cell = np.diag([L, a * np.sqrt(3), c])
        frac, planes = [], []
        x0 = 0.0
        for i in range(nA + nB):
            ai = aA if i < nA else aB
            src = bulk_strained["frac"] if i < nA else bulk_ref["frac"]
            for s, (x, y, z) in src:
                frac.append((s, ((x0 + x * ai) / L, y, z)))
            planes.append(x0)
            x0 += ai
        k = tuple(int(v) for v in KXX.split(",")) if KXX else ((1, 1, 2) if CHEAP else (1, 2, 3))
        axis, per = 0, aB
    out = scf(d, cell, frac, k)
    V = potential_cube(d)
    other = tuple(i for i in range(3) if i != axis)
    vp = V.mean(axis=other)
    n = len(vp)
    z = np.arange(n) * L / n
    perA = per * (1 + delta)                               # period of the strained region
    vmA, vmB = macro(z, vp, perA), macro(z, vp, per)
    vm = np.where(z < nA * perA, vmA, vmB)
    # final positions: interfaces midway between the last cation plane of one region and the first of
    # the next (cation planes at the cell edges of the construction, shifted by the relaxation)
    tA = nA * (c * (1 + delta) if kind == "zz" else a * (1 + delta))
    edges = [tA, L]                                      # A -> B at tA, B -> A at L (= 0)
    LA, LB = tA, L - tA

    def fit(vv, lo, hi):
        sel = (z >= lo) & (z <= hi)
        f = np.polyfit(z[sel], vv[sel], 1)
        return f, float(np.std(vv[sel] - np.polyval(f, z[sel])))
    fA, rA = fit(vmA, 0.3 * LA, 0.7 * LA)
    fB, rB = fit(vmB, tA + 0.3 * LB, tA + 0.7 * LB)
    per_c = c / 2 if kind == "zz" else a / 2               # spacing of cation planes along the stacking
    q0 = -per_c / 2                                        # midway between last A plane and first B plane
    offs = []
    for sft in (0.0, -0.25, 0.25):                        # a quarter of a bilayer either way
        q = q0 + sft * per_c
        o1 = np.polyval(fA, tA + q) - np.polyval(fB, tA + q)
        o2 = np.polyval(fA, q) - np.polyval(fB, L + q)
        offs.append(0.5 * (o1 + o2))
    # check of the averaging: offset from the mean potential of the central 20 percent of each layer
    # (for the field-free in-plane superlattice) against the line fits over the central 40 percent
    cA = (z >= 0.4 * LA) & (z <= 0.6 * LA)
    cB = (z >= tA + 0.4 * LB) & (z <= tA + 0.6 * LB)
    centre = float(vmA[cA].mean() - vmB[cB].mean())
    np.savetxt(os.path.join(d, "avg.dat"), np.c_[z, vp, vm], header="x or z (A), planar (eV), macroscopic (eV)")
    return {"dV_strained_minus_ref_eV": offs[0], "dV_shifted_eV": offs[1:],
            "field_A_eV_per_A": float(fA[0]), "field_B_eV_per_A": float(fB[0]),
            "fit_residual_eV": [rA, rB], "offset_from_layer_centres_eV": centre, "n_atoms": len(frac)}


def main():
    bulk = json.load(open(os.path.join(qe.ROOT, "results", "dft_bulk.json")))["GaN_ecut60"]
    a, c, u = bulk["a"], bulk["c"], bulk["u"]
    base = os.path.join(qe.RUNS, "defpot_cheap" if CHEAP else "defpot")
    out = {"description": __doc__.split("\n\n")[0], "delta": DELTA, "a": a, "c": c, "u": u, "settings": P}
    only = os.environ.get("ONLY")
    nx = int(os.environ.get("NX", "2"))                     # cells per layer along x (2; 3 as a check)
    nz = int(os.environ.get("NZ", "3"))                     # cells per layer along c (3; 4 as a check)
    for kind, nA, nB in (("zz", nz, nz), ("xx", nx, nx)):
        if only and kind != only:
            continue
        ref = bulk_state(base, kind, 0.0, a, c, u)
        res = {}
        # along c both signs cancel the second-order part of the field; along x one sign is the default
        # and XBOTH=1 adds the other sign, to measure the second-order part there too
        xboth = bool(os.environ.get("XBOTH"))
        for dl in ((+DELTA, -DELTA) if kind == "zz" or xboth else (+DELTA,)):
            st = bulk_state(base, kind, dl, a, c, u)
            sl = superlattice(base, kind, dl, a, c, st, ref, nA, nB)
            dEc = st["E_c_minus_V"] - ref["E_c_minus_V"] + sl["dV_strained_minus_ref_eV"]
            dEv = st["E_v_minus_V"] - ref["E_v_minus_V"] + sl["dV_strained_minus_ref_eV"]
            res["%+.3f" % dl] = {"bulk_dEc_minus_dV": st["E_c_minus_V"] - ref["E_c_minus_V"],
                                 "bulk_dEv_minus_dV": st["E_v_minus_V"] - ref["E_v_minus_V"],
                                 "gap_change": st["gap"] - ref["gap"], "superlattice": sl,
                                 "dE_c_eV": dEc, "dE_v_mean_eV": dEv,
                                 "dE_c_shifted_eV": [dEc - sl["dV_strained_minus_ref_eV"] + x for x in sl["dV_shifted_eV"]]}
            print(kind, dl, json.dumps(res["%+.3f" % dl]), flush=True)
        p = res["%+.3f" % DELTA]
        m = res.get("%+.3f" % -DELTA, {"dE_c_eV": 0.0, "dE_c_shifted_eV": [0.0, 0.0], "dE_v_mean_eV": 0.0,
                                       "gap_change": 0.0})
        span = 2 * DELTA if "%+.3f" % -DELTA in res else DELTA
        res["a_c_eV"] = (p["dE_c_eV"] - m["dE_c_eV"]) / span
        res["a_c_interface_shifted_eV"] = [(p["dE_c_shifted_eV"][i] - m["dE_c_shifted_eV"][i]) / span
                                           for i in range(2)]
        res["a_v_mean_eV"] = (p["dE_v_mean_eV"] - m["dE_v_mean_eV"]) / span
        res["gap_deformation_eV"] = (p["gap_change"] - m["gap_change"]) / span
        res["reference_gap_eV"] = ref["gap"]
        if kind == "zz":
            out["a_cz" if nz == 3 else "a_cz_check_n%d" % nz] = res
        else:
            key = ("a_ct" if nx == 2 else "a_ct_check_n%d" % nx) + ("_k" + KXX.replace(",", "") if KXX else "")
            out[key + ("_both_signs" if xboth else "")] = res
        print(kind, json.dumps({k: v for k, v in res.items() if not k.startswith("+") and not k.startswith("-")}), flush=True)
        pth = os.path.join(qe.ROOT, "results", "dft_defpot_convergence.json" if CHEAP else "dft_defpot.json")
        old = json.load(open(pth)) if os.path.exists(pth) else {}
        old.update(out)
        json.dump(old, open(pth, "w"), indent=1)


if __name__ == "__main__":
    main()
