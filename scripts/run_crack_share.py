"""What if part of the measured relaxation came from cracks instead of misfit dislocations?

Tensile AlGaN on GaN can crack before it forms misfit dislocations; the cracks then start the
dislocations, which "account for the majority of the strain relaxation" (Hearne et al., Appl. Phys.
Lett. 76, 1534 (2000)). X-ray maps measure the average relaxation r, whatever its cause. If a share
phi of r comes from the elastic opening of cracks, the dislocations carry only (1 - phi) r and their
length per area is L_A (1 - phi), while the piezoelectric term of Eq. (2) still sees all of r.

Density. The fit determines the product Lambda L_A of the relaxed Shen sample (the strained samples
have r = 0), so the charge per length of the dislocations is Lambda / (1 - phi), with its standard
deviation scaled alike.

Mobility. The lines are about 110 nm apart and scatter independently, so every line-scattering rate is
proportional to L_A: the mobility limit of the lines becomes mu_lines / (1 - phi). For each case of
results/line_aniso.json this script finds (i) the charge the measured drop then needs, and (ii) the
largest phi for which bare ends still lower the mobility below the measured value, with the scattering
of the strained samples added as in the Letter.

If the cracks instead leave the barrier next to the interface strained, the 2DEG of the doped Shen
barrier sees less of the relaxation too (scripts/run_depth_profile.py, fits with the relaxation next to
the interface as a parameter). The mobility part below holds either way.

Outputs results/crack_share.json.
"""

import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def cross(fa, inv, target):
    for i in range(1, len(inv)):
        if (inv[i - 1] - target) * (inv[i] - target) <= 0 and inv[i] != inv[i - 1]:
            return float(fa[i - 1] + (target - inv[i - 1]) * (fa[i] - fa[i - 1]) / (inv[i] - inv[i - 1]))
    return None


def main():
    A = json.load(open(os.path.join(ROOT, "results", "line_aniso.json")))
    U = json.load(open(os.path.join(ROOT, "results", "shen_uncertainty.json")))
    b = U["phi"]["0.5"]["fit_B"]
    f0, s0 = b["fraction_of_bulk"], b["fraction_sigma"]
    mu, refs = A["mu_cm2Vs"], A["mu_ref_cm2Vs"]
    phis = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    out = {"description": __doc__.split("\n\n")[0], "phi": phis, "density": [], "mobility": []}
    for p in phis:
        f, s = f0 / (1 - p), s0 / (1 - p)
        out["density"].append({"phi": p, "fraction_of_bare": f, "sigma": s, "bare_ends_sigma_away": (1 - f) / s})
    cases = [c for c in A["shen_77K"] if not c["label"].startswith("check")]
    phi_max = []
    for c in cases:
        fa = np.array([r["fraction_of_bare"] for r in c["rows"]])
        mul = np.array([r["mobility_lines_cm2Vs"] for r in c["rows"]])
        row = {"label": c["label"], "estimate": [], "bare_with_reference": []}
        for p in phis:
            inv = (1 - p) / mul
            est = [cross(fa, inv, 1 / mu - 1 / mr) for mr in refs]
            row["estimate"].append([e for e in est if e is not None])
            row["bare_with_reference"].append(max(1 / (inv[-1] + 1 / mr) for mr in refs))
        # largest crack share for which bare ends stay below the measured mobility for every reference
        lo, hi = 0.0, 0.99
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if max(1 / ((1 - mid) / mul[-1] + 1 / mr) for mr in refs) < mu:
                lo = mid
            else:
                hi = mid
        row["phi_max_bare_excluded"] = lo
        phi_max.append(lo)
        out["mobility"].append(row)
    out["phi_max_bare_excluded_min"] = min(phi_max)
    out["phi_max_bare_excluded_max"] = max(phi_max)
    # check: phi = 0 reproduces the bare-end mobilities of results/line_aniso.json
    out["check_phi0"] = max(abs(r["bare_with_reference"][0] - max(c["mobility_bare_with_reference_cm2Vs"])) /
                            max(c["mobility_bare_with_reference_cm2Vs"]) for r, c in zip(out["mobility"], cases))
    print(json.dumps({k: v for k, v in out.items() if k != "mobility"}, indent=1))
    for r in out["mobility"]:
        print(r["label"], round(r["phi_max_bare_excluded"], 3), [ (round(min(e), 2), round(max(e), 2)) if e else None for e in r["estimate"]])
    json.dump(out, open(os.path.join(ROOT, "results", "crack_share.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
