"""What relaxation the AlN/GaN densities of Mondal et al. (2025) imply for each dislocation charge.

Mondal et al. (Appl. Phys. Lett. 127, 243505 (2025)) fit the 2DEG density of AlN barriers of 3 to
18 nm on GaN with the layered-hexagonal (H) recipe and no dislocation term, and report the relaxation
r_app this needs (their Fig. 4(b); data/mondal2025_fig4b_read.json). The H recipe without a dislocation
term is Eq. (2) of the Letter with bare-end lines, so the charge change they fit is
r_app * s_bare, with s the change of interface charge per unit relaxation. The same charge change
with lines of another charge needs r = r_app * s_bare / s (first order in the strain). Slopes are those
of results/prediction.json for AlN on GaN (both constant sets; Mondal et al. use the HSE set).

Two readings: (a) r_app as reported; (b) r_app minus that of the thinnest barrier (3 nm, well below
the 6.5 nm critical thickness they estimate), treating it as a calibration offset, as the interface
charge is calibrated on strained samples in the Shen analysis.

usage: python3 scripts/run_mondal_relaxation.py -> results/mondal_relaxation.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def r3(x):
    return float("%.3g" % x)


def main():
    d = json.load(open(os.path.join(ROOT, "data", "mondal2025_fig4b_read.json")))
    P = json.load(open(os.path.join(ROOT, "results", "prediction.json")))["cases"]["AlN on GaN"]
    out = {"description": __doc__.split("\n\n")[0], "t_nm": d["t_nm"], "r_app": d["r_app"], "cases": {}}
    # check: the slope of their piezoelectric sheet charge (Fig. 4(c)) against our bare-end slope
    c4 = d["fig4c_check"]
    out["fig4c_slope_1e13cm2_per_unit_r"] = r3(float(np.polyfit(c4["r"], c4["P_PZ_1e13cm2"], 1)[0]))
    out["bare_end_slope_HSE_1e13cm2"] = r3(P["HSE"]["bare ends"]["slope_cm2_per_unit_R"] / 1e13)
    for cs in ("PBEsol", "HSE"):
        s = {k: P[cs][k]["slope_cm2_per_unit_R"] for k in ("bare ends", "Shen fraction", "neutral",
                                                             "electron counting")}
        row = {"factor": {k: r3(s["bare ends"] / v) for k, v in s.items()}}
        r0 = d["r_app"][0]
        for lab, base in (("as_reported", 0.0), ("offset_3nm_removed", r0)):
            row[lab] = {k: [r3((r - base) * s["bare ends"] / v) for r in d["r_app"]] for k, v in s.items()}
        # if X-ray maps gave the true relaxation r of the 18 nm barrier to +-0.05, the bound fraction f of
        # the bare-end charge follows from f = (r_app s_b / r - s_n) / (s_b - s_n); its error from r alone
        sb, sn = s["bare ends"], s["neutral"]
        ra = d["r_app"][-1] - r0
        ff = {}
        for rt in (0.4, 0.6, 0.8):
            f = (ra * sb / rt - sn) / (sb - sn)
            df = abs(ra * sb / rt ** 2 * 0.05 / (sb - sn))
            ff["r=%.1f" % rt] = {"f": r3(f), "f_err_from_r_0.05": r3(df)}
        row["xray_test_18nm_offset_removed"] = ff
        out["cases"][cs] = row
        print(cs, row["factor"], row["as_reported"]["neutral"], row["offset_3nm_removed"]["neutral"])
    json.dump(out, open(os.path.join(ROOT, "results", "mondal_relaxation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
