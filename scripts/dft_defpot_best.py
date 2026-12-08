"""Best estimate of the conduction-band deformation potentials from the convergence runs.

Inputs: results/dft_defpot.json (production settings, 40 Ry, k mesh (1, 2, 3) for the in-plane
superlattice) and results/dft_defpot_convergence.json (CHEAP=1 runs of scripts/dft_defpot.py at 30 Ry;
the keys with _k123 or _k234 use that k mesh for the in-plane superlattice, the others the coarse mesh
(1, 1, 2)). Along c the value is converged: four-cell layers and the lower cutoff with a coarser mesh
change it by a few hundredths of an eV. In the plane the superlattice line-up converges slowly with the
thickness of the layers and depends on the k mesh, and the strain of one sign carries a second-order
part. The estimate below takes

    a_ct = (central difference of both signs, two-cell layers, k mesh (1, 2, 3))
           + (change of the + sign line-up from two- to four-cell layers) / delta,

the thickness change counted for both signs, as the first-order line-up is odd in the strain. Its range
runs from the four-cell value with the same thickness correction for the remaining layers as from three to
four cells, and the k-mesh change (1, 2, 3) -> (2, 3, 4) of two-cell layers, to the one-sign value of
four-cell layers (no second-order or further corrections).

Outputs results/dft_defpot_best.json.
"""

import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    P = json.load(open(os.path.join(ROOT, "results", "dft_defpot.json")))
    C = json.load(open(os.path.join(ROOT, "results", "dft_defpot_convergence.json")))
    d = P["delta"]
    lu = lambda r, s="+0.020": r[s]["superlattice"]["dV_strained_minus_ref_eV"]
    out = {"description": __doc__.split("\n\n")[0], "delta": d}
    # along c
    out["a_cz"] = P["a_cz"]["a_c_eV"]
    out["a_cz_range"] = P["a_cz"]["a_c_interface_shifted_eV"]
    out["a_cz_checks"] = {"four-cell layers, 30 Ry": C["a_cz_check_n4"]["a_c_eV"],
                          "three-cell layers, 30 Ry": C["a_cz"]["a_c_eV"]}
    # in the plane
    both = C["a_ct_k123_both_signs"]["a_c_eV"]
    n2, n3, n4 = lu(C["a_ct_k123"]), lu(P["a_ct_check_n3"]), lu(C["a_ct_check_n4_k123"])
    thick = 2 * (n4 - n2) / (2 * d)                       # both signs, per unit strain
    best = both + thick
    if "a_ct_check_n4_k123_both_signs" in C:
        # both signs computed with four-cell layers: use them directly, and keep the estimate above as a
        # check of the assumption that the thickness change is odd in the strain
        out["a_ct_estimate_from_two_cell_layers"] = best
        best = C["a_ct_check_n4_k123_both_signs"]["a_c_eV"]
        out["a_ct_four_cell_both_signs"] = best
    further = 2 * (n4 - n3) / (2 * d)                     # one more step of the same size
    kmesh = 2 * (lu(C["a_ct_k234"]) - n2) / (2 * d)
    out["a_ct"] = best
    out["a_ct_range"] = [best + further + kmesh, min(best, C["a_ct_check_n4_k123"]["a_c_eV"])]
    if "a_ct_check_n4_k123_both_signs" in C:
        # four-cell layers with both signs: the range runs from one more thickness step of the size of
        # the step from three to four cells plus the k-mesh change, to no further change
        out["a_ct_range"] = [best + further + kmesh, best]
    out["a_ct_parts"] = {"one sign, two-cell layers, production": P["a_ct"]["a_c_eV"],
                         "one sign, two-cell layers, 30 Ry, k (1,2,3)": C["a_ct_k123"]["a_c_eV"],
                         "both signs, two-cell layers, 30 Ry, k (1,2,3)": both,
                         "one sign, three-cell layers, production": P["a_ct_check_n3"]["a_c_eV"],
                         "one sign, four-cell layers, 30 Ry, k (1,2,3)": C["a_ct_check_n4_k123"]["a_c_eV"],
                         "one sign, two-cell layers, 30 Ry, k (2,3,4)": C["a_ct_k234"]["a_c_eV"],
                         "second-order part removed by both signs": both - C["a_ct_k123"]["a_c_eV"],
                         "thickness, two to four cells": thick,
                         "thickness, three to four cells": further,
                         "k mesh (1,2,3) to (2,3,4)": kmesh,
                         "cutoff 40 to 30 Ry, two-cell layers": C["a_ct_k123"]["a_c_eV"] - P["a_ct"]["a_c_eV"]}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "dft_defpot_best.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
