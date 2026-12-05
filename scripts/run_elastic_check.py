"""How much the elastic-constant ratio C13/C33 matters (reviewer question on Table I).

Dreyer et al. (Phys. Rev. X 6, 021038 (2016)) give P_H, e31 and e33 but no
elastic constants, so every analysis with their HSE constants uses our PBEsol
C13/C33 (data/dreyer2016_constants.json, note). Here we ask how much the line
charge from the Shen series would move if C13/C33 were different.

In Eq. (2) of the Letter the ratio enters only through the piezoelectric term
2 r eps_c (e31 - e33 C13/C33). The interface calibration is fitted to the
strained samples (r = 0), so a change of the ratio by d moves only the relaxed
sample, by -2 r eps_c e33 d, and the fitted line charge absorbs it exactly:
Lambda L_A changes by +2 r eps_c e33 d with L_A = 2 r |eps_c| / b, so
d Lambda = b e33 d (eps_c > 0, stretched barrier). This is exact within the
model, since Lambda enters the Schroedinger-Poisson solution only through the
interface charge.

For Al0.22Ga0.78N the script gives d Lambda for a 10 percent change of C13/C33,
with the PBEsol and with the HSE e33, in e/nm and as a fraction of the
bare-end charge P_H b.
Outputs results/elastic_check.json.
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
    out = {"C13_over_C33_used": {m: d[m]["C13_over_C33"] for m in ("AlN", "GaN")}, "x": 0.22, "cases": {}}
    for lab, D in (("PBEsol", d), ("HSE", d_hse)):
        m = M.algan(0.22, 300.0, D)
        b = m["a"] * 1e-10
        dr = 0.10 * m["C13_over_C33"]
        dlam = b * m["e33"] * dr / QE * 1e-9                    # e/nm
        bare = m["P_H"] * b / QE * 1e-9
        out["cases"][lab] = {"C13_over_C33_alloy": m["C13_over_C33"], "e33_alloy": m["e33"],
                             "dLambda_e_per_nm_for_10pct": dlam, "bare_end_e_per_nm": bare,
                             "d_fraction_for_10pct": dlam / bare}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "elastic_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
