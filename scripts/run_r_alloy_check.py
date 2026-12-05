"""Two small checks asked for by reviewers.

1. Error of the relaxation of the Shen sample. Shen et al. (2000) report
   "about 78.0%" with no error. The relaxation is R = (a - a_GaN)/(a_x - a_GaN),
   with a the measured in-plane lattice constant of the barrier and a_x that of
   relaxed Al_xGa_{1-x}N (linear in x, src/nmp/materials.py). Keeping a fixed,
   an error in the Al content x moves R through a_x. The script gives R for
   x = 0.22 -+ 0.01 when R = 0.78 at x = 0.22.

2. Transfer of the Shen line charge to Al0.3Ga0.7N. The prediction for the
   test of bound versus trapped charge (scripts/run_prediction.py) enters the
   Shen charge as the same fraction f of the bare-end charge P_H b. The script
   gives P_H b at x = 0.22 and 0.30 with both constant sets.

Output: results/r_alloy_check.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")
QE = 1.602176634e-19


def main():
    d = M.dft()
    dre = json.load(open(os.path.join(ROOT, "data", "dreyer2016_constants.json")))
    d_hse = {m: {"P_H": dre[m]["P_H"], "e31_proper": dre[m]["e31_proper"], "e33": dre[m]["e33"],
                 "C13_over_C33": d[m]["C13_over_C33"]} for m in ("AlN", "GaN")}
    a_gan = M.algan(0.0, 300.0, d)["a"]
    x0, r0 = 0.22, 0.78
    a_meas = a_gan + r0 * (M.algan(x0, 300.0, d)["a"] - a_gan)
    rx = {}
    for x in (0.21, 0.22, 0.23):
        rx["%.2f" % x] = (a_meas - a_gan) / (M.algan(x, 300.0, d)["a"] - a_gan)
    out = {"R_at_x": rx,
           "max_shift_of_R_for_dx_0.01": max(abs(v - r0) for v in rx.values()),
           "bare_end_e_per_nm": {}}
    for lab, D in (("PBEsol", d), ("HSE", d_hse)):
        row = {}
        for x in (0.22, 0.30):
            m = M.algan(x, 300.0, D)
            row["%.2f" % x] = m["P_H"] * m["a"] * 1e-10 / QE * 1e-9
        row["relative_change_0.22_to_0.30"] = row["0.30"] / row["0.22"] - 1.0
        out["bare_end_e_per_nm"][lab] = row
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "r_alloy_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
