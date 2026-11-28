"""Check of the thickness of the thickest x = 0.25 sample of Hiroki et al.

Their Fig. 3 plots this sample at about 90 nm (used in run_hiroki.py), while
the text quotes 95 nm for the x = 0.25 sample whose map shows relaxation. This
script repeats the x = 0.25 analysis with 95 nm and reports, for every surface
barrier, treatment of the room-temperature excess and line charge, the change
of the relaxation needed. Outputs results/hiroki_95nm_check.json.
"""

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_hiroki as H  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")


def main():
    d = M.dft()
    data = json.load(open(os.path.join(ROOT, "data", "hiroki2002_digitized.json")))
    base = json.load(open(os.path.join(ROOT, "results", "hiroki_analysis.json")))
    shen_f, ratio = base["shen_fraction"], base["ratio_77K_over_RT_40nm"]
    d95 = copy.deepcopy(data)
    d95["fig3_RT"]["0.25"]["t_nm"] = [35, 65, 95]
    H.RELAXED = dict(H.RELAXED)
    H.RELAXED["0.25"] = [95]
    out = {"description": __doc__.split("\n\n")[0], "cases": [], "max_abs_change": 0.0}
    for tr, sc in (("as_measured", 1.0), ("scaled_to_77K", ratio["0.25"])):
        o = H.analyse_x("0.25", d95, sc, d, shen_f)
        for p, v in o["phi"].items():
            r95 = v["relaxed"]["95"]["R_needed"]
            r90 = base[tr]["0.25"]["phi"][p]["relaxed"]["90"]["R_needed"]
            for k in r95:
                if r95[k] is not None and r90[k] is not None:
                    dr = r95[k] - r90[k]
                    out["cases"].append({"treatment": tr, "phi_B": p, "line_charge": k,
                                         "R_90nm": r90[k], "R_95nm": r95[k], "change": dr})
                    out["max_abs_change"] = max(out["max_abs_change"], abs(dr))
    json.dump(out, open(os.path.join(ROOT, "results", "hiroki_95nm_check.json"), "w"), indent=1)
    print("largest change of the relaxation needed:", out["max_abs_change"])


if __name__ == "__main__":
    main()
