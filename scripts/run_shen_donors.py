"""Test of the assumption that the barrier donors are fully ionized (Shen series).

At 77 K part of the Si donors in the undepleted doped barrier may hold their
electrons. This script repeats the 77 K analysis of run_shen.py (calibration on
the four strained samples at the best surface barrier, then the line charge
of the relaxed sample) with donors at a fixed depth below the barrier
conduction band, as a test with depths of 20 and 60 meV, and reports the
change of the fitted line charge. Outputs results/shen_donor_check.json.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")


def main():
    d = M.dft()
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    base = json.load(open(os.path.join(ROOT, "results", "shen_analysis.json")))["baseline"]
    out = {"description": __doc__.split("\n\n")[0], "cases": {}}
    for key, mu2 in (("77K_mu2_0", 0.0), ("77K_mu2_83", 83.0)):
        b = base[key]
        row = {"full_ionization": {"Lambda_fit_e_per_nm": b["Lambda_fit_e_per_nm"],
                                   "rms_log_misfit_pseudomorphic": b["rms_log_misfit_pseudomorphic"]}}
        for ed in (0.02, 0.06):
            S.ED = ed
            r = S.analyse(77.0, d, data, mu2, phi_grid=(b["phi_B_eV"],))
            row["Ed_%g" % ed] = {"Lambda_fit_e_per_nm": r["Lambda_fit_e_per_nm"],
                                 "rms_log_misfit_pseudomorphic": r["rms_log_misfit_pseudomorphic"],
                                 "n2DEG_model_relaxed_neutral": r["predictions_t100"]["neutral lines"]["n2DEG_model"],
                                 "n_barrier_model_t100": r["coherent_t100"]["n_barrier_model"]}
            print(key, ed, json.dumps(row["Ed_%g" % ed]), flush=True)
        S.ED = None
        out["cases"][key] = row
    json.dump(out, open(os.path.join(ROOT, "results", "shen_donor_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
