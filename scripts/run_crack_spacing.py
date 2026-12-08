"""How closely spaced would cracks in the relaxed Shen barrier have to be?

AlGaN under tension on c-plane GaN starts to relax by cracking, and misfit dislocations follow (Lee et
al., Appl. Phys. Lett. 85, 6164 (2004); Hearne et al., Appl. Phys. Lett. 76, 1534 (2000)). The density
of the Shen sample measures the relaxation r1 within about 10 nm of the interface
(run_depth_profile.py). Interface dislocations relax every height equally, but a crack running down to
the interface opens most at the top and not at all at its tip on the interface, so cracks relax the
barrier next to the interface least. If cracks supply a part dr of the X-ray relaxation r = 0.78,
r1 lies between r - dr (no crack relief next to the interface) and r.

Channel-crack mechanics (film and substrate elastically alike, Dundurs alpha = beta = 0): a crack
through a film of thickness h in biaxial tension sigma releases G = Z sigma^2 h / Ebar per unit area of
crack, Z = 1.976, Ebar = E / (1 - nu^2) (Mei, Pang and Huang, Int. J. Fract. 148, 331 (2008), Eq. (1)).
Its average opening is delta = 2 G / sigma (Hutchinson, DCAMM notes 1996). For parallel cracks a
distance H apart the release becomes G = (l sigma^2 / Ebar) tanh(H / 2l) with l = 1.98 h (Xia and
Hutchinson, J. Mech. Phys. Solids 48, 1107 (2000)); its H -> infinity limit, 1.98, matches Z. The
strain relieved across one family of cracks is delta / H, and with sigma / Ebar = (1 + nu) eps for a
biaxial strain eps, the share of the mismatch relieved is

    dr(H) = 2 (1 + nu) l tanh(H / 2l) / H        (one family of parallel cracks),

and 3/2 of that, at the same spacing, for three families at 60 degrees (sum of cos^2 over the
families). The relaxation already taken up by dislocations lowers sigma and so the openings, so these
spacings are upper limits for a given dr: real cracks would have to be closer still.

The script gives the spacing needed for the crack part of the relaxation to bring r1 down to the
values that matter: 0.6 (estimate 0.58 of the bare-end charge), the mobility limit for bare ends and
the density value for bare ends (results/depth_profile.json, results/crack_share.json).

Outputs results/crack_spacing.json.
"""

import json
import os

import numpy as np
from scipy.optimize import brentq

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
H_FILM = 103.0          # nm, 100 nm doped barrier + 3 nm spacer
R_XRAY = 0.78
Z = 1.976
L_OVER_H = 1.98


def dr_one(H, h=H_FILM, nu=0.26):
    l = L_OVER_H * h
    return 2 * (1 + nu) * l * np.tanh(H / (2 * l)) / H


def main():
    nu = json.load(open(os.path.join(ROOT, "results", "core_width.json")))["poisson_ratio"]
    D = json.load(open(os.path.join(ROOT, "results", "depth_profile.json")))
    C = json.load(open(os.path.join(ROOT, "results", "crack_share.json")))
    targets = {"r1 = 0.6": 0.6,
               "mobility limit for bare ends": R_XRAY * (1 - C["phi_max_bare_excluded_min"]),
               "density needs for bare ends": D["relaxation_needed_near_interface"]["bare ends"]["R_needed"]}
    out = {"description": __doc__.split("\n\n")[0], "film_nm": H_FILM, "poisson_ratio": nu, "Z": Z,
           "l_over_h": L_OVER_H, "cases": {}}
    for name, r1 in targets.items():
        need = R_XRAY - r1
        one = brentq(lambda H: dr_one(H, nu=nu) - need, 1.0, 1e7)
        three = brentq(lambda H: 1.5 * dr_one(H, nu=nu) - need, 1.0, 1e7)
        out["cases"][name] = {"r1": r1, "crack_part_of_r": need, "spacing_one_family_um": one / 1000,
                              "spacing_three_families_um": three / 1000}
    # checks: the isolated-crack limit of the array formula reproduces Z, and dr ~ 2 (1+nu) 1.98 h / H
    out["check_isolated_limit"] = abs(L_OVER_H - Z) / Z
    out["check_dilute_formula"] = abs(dr_one(1e6, nu=nu) * 1e6 / (2 * (1 + nu) * L_OVER_H * H_FILM) - 1)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "crack_spacing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
