"""Thickness check of the electron-counting slab test (reviewer question: does a
thicker slab change the face charge?).

scripts/dft_slab.py computes the bare face charge of electron-counting slabs of
four and six formula units. Here the same calculation (same code path,
dft_slab.run_slab, same cutoffs, k mesh, vacuum, pseudo-hydrogens and eps_inf
from results/dft_slab.json) is repeated for eight formula units, and for four
formula units in a fresh directory as a reproduction check of the stored value
with the current installation (Quantum ESPRESSO 6.7, Ubuntu package).

The potential drop across the slab grows with its thickness; the slab must stay
insulating (gap reported). Runs go to dft/runs/thick/slab_<material>_<n>.
Output: results/dft_slab_thick.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import dft_slab as S  # noqa: E402
from nmp import qe  # noqa: E402

EPS0 = 8.8541878128e-12


def main():
    bulk = json.load(open(os.path.join(qe.ROOT, "results", "dft_bulk.json")))
    stored = json.load(open(os.path.join(qe.ROOT, "results", "dft_slab.json")))
    path = os.path.join(qe.ROOT, "results", "dft_slab_thick.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    orig_runs = qe.RUNS
    jobs = [a.split(":") for a in sys.argv[1:]] or [["AlN", "4"], ["AlN", "8"], ["GaN", "4"], ["GaN", "8"]]
    for name, n in jobs:
        n = int(n)
        b = bulk[name + "_ecut70"]
        eps_zz = stored[name]["eps_inf"]["eps_zz"]
        qe.RUNS = os.path.join(orig_runs, "thick")      # separate tree, so earlier runs are not reused
        os.makedirs(qe.RUNS, exist_ok=True)
        r = S.run_slab(name, n, b)
        qe.RUNS = orig_runs
        sig = EPS0 * (r["vacuum_field_V_per_m"] - eps_zz * r["field_V_per_m"])
        row = out.setdefault(name, {"P_ZB": stored[name]["prediction_P_H_minus_P_f_ZB"],
                                    "stored_4_6": stored[name]["sigma_from_field_Cm2"], "runs": {}})
        row["runs"][str(n)] = {"sigma_Cm2": float(sig), "gap_eV": r["gap_eV"], "detail": r}
        print(name, n, "sigma = %.4f C/m2, gap %.2f eV" % (sig, r["gap_eV"]), flush=True)
        json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
