"""Could the parallel channel seen at 300 K also be present at 77 K, and what would it do to Lambda?

The 300 K Hall densities of the Shen samples exceed the 77 K ones (scripts/run_shen_300K.py). The
baseline explanation is a channel that conducts at 300 K and is frozen out at 77 K. This script tests
the alternative that the same channel (sheet density n_p, the same at both temperatures, as for a
degenerate layer near the GaN/sapphire interface; Look and Molnar, Appl. Phys. Lett. 70, 3377 (1997))
is still there at 77 K, with mobilities mu_300 and mu_77 of its own.

Step 1: for each (n_p, mu_300, mu_77) on a grid, the 2DEG density is extracted at both temperatures
from the two-channel Hall formulas and compared; the 2DEG density does not depend on temperature. The
fits that match as well as the frozen-channel fit (rms log difference <= its value) are kept.

Step 2: for a spread of these fits, from the smallest to the largest correction of the 77 K densities,
the 77 K analysis of scripts/run_shen.py is repeated on the corrected densities, giving Lambda.

Outputs results/shen_parallel77.json.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import run_shen as S  # noqa: E402
from nmp import materials as M  # noqa: E402

ROOT = os.path.join(HERE, "..")


def main(n_refit=7):
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    n3 = np.array(data["ns_300K_1e13cm2"]) * 1e13
    m3 = np.array(data["mu_300K_cm2Vs"], dtype=float)
    n7 = np.array(data["ns_77K_1e13cm2"]) * 1e13
    m7 = np.array(data["mu_77K_cm2Vs"], dtype=float)
    frozen = json.load(open(os.path.join(ROOT, "results", "shen_300K.json")))["best"]["rms_log"]
    same_mu, fits = [], []
    for n_p in np.logspace(11, 14.5, 141):
        for mu3 in np.logspace(0, 3.5, 141):
            a = np.array([S.split(n3[i], m3[i], n_p, mu3)[0] for i in range(6)])
            if not np.all(np.isfinite(a)):
                continue
            for mu7 in np.logspace(0, 3.5, 141):
                b = np.array([S.split(n7[i], m7[i], n_p, mu7)[0] for i in range(6)])
                if not np.all(np.isfinite(b)):
                    continue
                rms = float(np.sqrt(np.mean(np.log(a / b) ** 2)))
                if abs(np.log(mu3 / mu7)) < 0.03:
                    same_mu.append((rms, n_p, mu3))
                if rms <= frozen:
                    fits.append((rms, float(n_p), float(mu3), float(mu7), (b / n7).tolist()))
    same_mu.sort()
    out = {"description": __doc__.split("\n\n")[0],
           "frozen_channel_rms_log": frozen,
           "no_channel_rms_log": float(np.sqrt(np.mean(np.log(n3 / n7) ** 2))),
           "same_mobility_best": {"rms_log": same_mu[0][0], "n_p_cm2": same_mu[0][1],
                                  "mu_cm2Vs": same_mu[0][2]},
           "n_fits_as_good_as_frozen": len(fits)}
    if not fits:
        json.dump(out, open(os.path.join(ROOT, "results", "shen_parallel77.json"), "w"), indent=1)
        return
    # relaxed-sample correction factor of the 77 K density, n1/nH at t = 100 nm
    fits.sort(key=lambda f: f[4][-1])
    corr = [f[4][-1] for f in fits]
    out["relaxed_77K_correction_range"] = [min(corr), max(corr)]
    out["strained_77K_correction_range"] = [min(min(f[4][:4]) for f in fits), max(max(f[4][:4]) for f in fits)]
    out["mu_77_range_cm2Vs"] = [min(f[3] for f in fits), max(f[3] for f in fits)]
    out["n_p_range_cm2"] = [min(f[1] for f in fits), max(f[1] for f in fits)]
    idx = sorted(set(np.linspace(0, len(fits) - 1, n_refit).round().astype(int)))
    d = M.dft()
    lam_bare = None
    refits = []
    for k in idx:
        rms, n_p, mu3, mu7, fac = fits[k]
        c = dict(data)
        n1, mu1 = zip(*[S.split(n7[i], m7[i], n_p, mu7) for i in range(6)])
        c["ns_77K_1e13cm2"] = [v / 1e13 for v in n1]
        c["mu_77K_cm2Vs"] = list(mu1)
        res = S.analyse(77.0, d, c, 0.0)
        lam_bare = res["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"]
        row = {"rms_log": rms, "n_p_cm2": n_p, "mu_300_cm2Vs": mu3, "mu_77_cm2Vs": mu7,
               "density_factor_77K": fac, "Lambda_fit_e_per_nm": res["Lambda_fit_e_per_nm"],
               "Lambda_over_bare": res["Lambda_fit_e_per_nm"] / lam_bare,
               "phi_B_eV": res["phi_B_eV"], "rms_pseudomorphic": res["rms_log_misfit_pseudomorphic"]}
        refits.append(row)
        print(json.dumps(row), flush=True)
    out["refits"] = refits
    out["Lambda_over_bare_range"] = [min(r["Lambda_over_bare"] for r in refits),
                                     max(r["Lambda_over_bare"] for r in refits)]
    json.dump(out, open(os.path.join(ROOT, "results", "shen_parallel77.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "refits"}, indent=1))


if __name__ == "__main__":
    main()
