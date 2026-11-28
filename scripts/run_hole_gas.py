"""Hole gases at relaxing GaN/AlN interfaces.

At a metal-polar GaN/AlN interface the polarization charge is negative and
holds a two-dimensional hole gas (about 5e13 cm^-2 in 13 nm GaN coherently
strained on AlN, Chaudhuri et al., Science 365, 1454 (2019)). The GaN is
compressed, so its misfit lines have the sign of the compressed AlGaN of the
Elwaradi series, and the holes sit at the very interface where the lines
form. This script reads the GaN-on-AlN case of results/prediction.json
(Eq. (2) of the Letter, both sets of constants) and gives:

1. the interface charge at the relaxation r = 1 - 0.6/2.4 = 0.75, i.e. a
   remaining compressive strain of 0.6 percent, the value reported for the
   200 nm GaN layer of Cao et al., Appl. Phys. Lett. 128, 033504 (2026);
2. the relaxation at which the interface charge reaches zero for each line
   charge (no hole gas can remain beyond it), or None if it stays negative up
   to full relaxation.

Only the sheet charge is computed. The hole density also depends on the rest
of the stack (surface, top barrier, doping), so these numbers say when a hole
gas is possible, not its density.

Outputs results/hole_gas.json.
"""

import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R_CAO = 1 - 0.006 / 0.024145500156788947   # 0.6 percent left of the 2.41 percent mismatch


def main():
    pred = json.load(open(os.path.join(ROOT, "results", "prediction.json")))["cases"]["GaN on AlN"]
    out = {"r_cao": R_CAO, "cases": {}}
    for const, c in pred.items():
        row = {"coherent_1e13": c["coherent_cm2"] / 1e13, "f_zero_relaxed": c["f_zero_relaxed"]}
        for name in ("bare ends", "Shen fraction", "neutral", "trapped (Shen)", "electron counting"):
            s = c[name]["slope_cm2_per_unit_R"]
            sig = lambda r: (c["coherent_cm2"] + r * s) / 1e13
            r0 = -c["coherent_cm2"] / s if s > 0 else None
            row[name] = {"slope_1e13": s / 1e13, "at_r_cao_1e13": sig(R_CAO), "at_r1_1e13": sig(1.0),
                         "r_zero": r0 if (r0 is not None and r0 <= 1) else None}
        out["cases"][const] = row
        print(const, json.dumps(row))
    json.dump(out, open(os.path.join(ROOT, "results", "hole_gas.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
