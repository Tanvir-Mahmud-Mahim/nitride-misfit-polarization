"""How wide is the core of a misfit dislocation in GaN? A Peierls-Nabarro estimate.

The mobility of the relaxed Shen sample depends on how far the Burgers vector of each line is spread
along the interface (scripts/run_line_aniso.py, cases with cores of 0.3 and 1 nm). In the
Peierls-Nabarro model the Burgers vector spreads over a Lorentzian of half-width

    zeta = d / 2                (screw)       to       zeta = d / (2 (1 - nu))     (edge),

where d is the spacing of the lattice planes on either side of the glide plane and nu the Poisson ratio
(Hirth and Lothe, Theory of Dislocations, 2nd ed., Wiley 1982, Ch. 8). Mixed dislocations lie between
the two. The model is rough for covalent crystals, but it gives the scale.

Glide planes of the misfit dislocations reported in nitrides: basal (0001) for the 60 and 30 degree
lines (spacing c / 2 between Ga-N double layers), pyramidal {1-101} and {11-22} for a + c lines.
Interplanar spacings of the hexagonal lattice:
    1 / d^2 = 4 (h^2 + h k + k^2) / (3 a^2) + l^2 / c^2.
nu is the Voigt average of the measured elastic constants (Polian et al. 1996).

Outputs results/core_width.json.
"""

import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
C11, C12, C13, C33, C44 = 390.0, 145.0, 106.0, 398.0, 105.0      # GPa, Polian et al. (1996)
A, C = 0.3189, 0.5185                                            # nm, GaN


def voigt_poisson():
    """Isotropic Voigt averages of a hexagonal crystal: bulk and shear modulus, Poisson ratio."""
    C66 = 0.5 * (C11 - C12)
    K = (2 * (C11 + C12) + C33 + 4 * C13) / 9
    G = (2 * C11 + C33 - C12 - 2 * C13 + 6 * C44 + 3 * C66) / 15
    return K, G, (3 * K - 2 * G) / (2 * (3 * K + G))


def spacing(h, k, l):
    return 1 / np.sqrt(4 * (h * h + h * k + k * k) / (3 * A * A) + l * l / (C * C))


def main():
    K, G, nu = voigt_poisson()
    planes = {"basal (0001), between Ga-N double layers": C / 2,
              "pyramidal {1-101}": spacing(1, -1, 1),
              "pyramidal {11-22}": spacing(1, 1, 2)}
    out = {"description": __doc__.split("\n\n")[0], "voigt_bulk_GPa": K, "voigt_shear_GPa": G,
           "poisson_ratio": nu, "planes": {}}
    for name, d in planes.items():
        out["planes"][name] = {"d_nm": d, "zeta_screw_nm": d / 2, "zeta_edge_nm": d / (2 * (1 - nu))}
    z = [v for p in out["planes"].values() for v in (p["zeta_screw_nm"], p["zeta_edge_nm"])]
    out["zeta_min_nm"], out["zeta_max_nm"] = min(z), max(z)
    # check: the spacings from reciprocal lattice vectors, d = 2 pi / |h b1 + k b2 + l b3|
    a1, a2, a3 = np.array([A, 0, 0]), np.array([-A / 2, A * np.sqrt(3) / 2, 0]), np.array([0, 0, C])
    vol = a1 @ np.cross(a2, a3)
    b1, b2, b3 = (2 * np.pi * np.cross(a2, a3) / vol, 2 * np.pi * np.cross(a3, a1) / vol,
                  2 * np.pi * np.cross(a1, a2) / vol)
    err = 0.0
    for h, k, l in ((1, 1, 2), (1, -1, 1), (0, 0, 2)):
        err = max(err, abs(2 * np.pi / np.linalg.norm(h * b1 + k * b2 + l * b3) - spacing(h, k, l)))
    out["check_spacing_reciprocal_nm"] = err
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "results", "core_width.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
