"""Checks of the analyses added in answer to reviewer questions (elastic-constant
ratio, error of the relaxation, slab thickness)."""

import copy
import json
import os
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from nmp import materials as M, polarization as PZ  # noqa: E402

QE = 1.602176634e-19


def test_elastic_ratio_shift_is_absorbed_by_line_charge():
    """A change d of C13/C33, with the calibration refitted at r = 0, is matched
    exactly by a change b e33 d of the line charge (Eq. (2) of the Letter)."""
    d = M.dft()
    film, sub = M.algan(0.22, 300.0, d), M.algan(0.0, 300.0, d)
    film2 = copy.deepcopy(film)
    delta = 0.1 * film["C13_over_C33"]
    film2["C13_over_C33"] += delta
    r, lam = 0.78, -0.84e-9 * QE
    cal = PZ.sigma_decomposed(film2, sub, 0.0, 0.0) - PZ.sigma_decomposed(film, sub, 0.0, 0.0)
    dlam = film["a"] * 1e-10 * film["e33"] * delta
    s_old = PZ.sigma_decomposed(film, sub, r, lam)
    s_new = PZ.sigma_decomposed(film2, sub, r, lam + dlam) - cal
    assert abs(s_new - s_old) < 1e-12
    out = json.load(open(os.path.join(ROOT, "results", "elastic_check.json")))
    assert abs(out["cases"]["PBEsol"]["dLambda_e_per_nm_for_10pct"] - dlam / QE * 1e-9) < 1e-6


def test_relaxation_shift_from_al_content():
    out = json.load(open(os.path.join(ROOT, "results", "r_alloy_check.json")))
    r = out["R_at_x"]
    assert r["0.21"] > r["0.22"] > r["0.23"]
    assert abs(r["0.22"] - 0.78) < 1e-9
    assert 0.03 < out["max_shift_of_R_for_dx_0.01"] < 0.05
    for row in out["bare_end_e_per_nm"].values():
        assert abs(row["relative_change_0.22_to_0.30"]) < 0.005


def test_slab_thickness_check():
    """Thicker electron-counting slabs keep the face charge near P_ZB."""
    thick = json.load(open(os.path.join(ROOT, "results", "dft_slab_thick.json")))["AlN"]
    stored = json.load(open(os.path.join(ROOT, "results", "dft_slab.json")))["AlN"]
    four, six = stored["sigma_from_field_Cm2"]
    assert abs(thick["runs"]["4"]["sigma_Cm2"] - four) < 1e-4          # fresh run reproduces
    assert abs(thick["runs"]["8"]["sigma_Cm2"] - six) < 1e-3            # converged in thickness
    assert abs(thick["runs"]["8"]["sigma_Cm2"] - thick["P_ZB"]) < 2e-3
    assert thick["runs"]["8"]["gap_eV"] > 0.5                           # still insulating


def test_trapped_limit_two_pictures_agree():
    # electrostatic energy of a trapped electron on a misfit line next to the electron gas:
    # linear screening and the emptied-strip picture agree; the gate share is a few percent
    import importlib.util
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("tl", os.path.join(here, "..", "scripts", "run_trapped_limit.py"))
    tl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl)
    import numpy as np
    n, r0, q = 0.645e17, 0.25e-9, 0.845
    u = tl.u_per_charge(n, r0)
    u_depl = tl.QE / 1e-9 / (2 * np.pi * tl.EPS_R * tl.EPS0) * np.log(q * 1e9 / n / r0)
    assert abs(u / u_depl - 1) < 0.03
    d = json.load(open(os.path.join(here, "..", "results", "trapped_limit.json")))
    lo, hi = d["summary"]["gate_share"]
    assert 0.03 < lo < hi < 0.15


def test_mondal_relaxation_scales_with_line_charge():
    # the relaxation inferred from AlN/GaN densities with the H recipe (bare ends) grows by
    # s_bare / s for lines of slope s; neutral lines need about twice as much
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "mondal_relaxation.json")))
    P = json.load(open(os.path.join(here, "..", "results", "prediction.json")))["cases"]["AlN on GaN"]
    for c in ("PBEsol", "HSE"):
        row = d["cases"][c]
        assert row["as_reported"]["bare ends"] == [float("%.3g" % r) for r in d["r_app"]]
        fac = P[c]["bare ends"]["slope_cm2_per_unit_R"] / P[c]["neutral"]["slope_cm2_per_unit_R"]
        assert abs(row["factor"]["neutral"] - fac) < 0.01
        assert 2.0 < fac < 2.3
        assert max(row["as_reported"]["neutral"]) < 1.0


def test_mondal_recipe_is_bare_ends():
    # the piezoelectric sheet charge of Mondal et al. (Fig. 4(c)) falls with relaxation at the
    # bare-end slope of Eq. (2), so their H recipe has no dislocation term
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "mondal_relaxation.json")))
    assert abs(d["fig4c_slope_1e13cm2_per_unit_r"] / d["bare_end_slope_HSE_1e13cm2"] - 1) < 0.03


def test_gate_share_is_an_upper_limit_for_spread_levels():
    # dq/dE = 1/(u + 1/g) <= 1/u: spreading the trap levels in energy can only lower the gate response
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "trapped_limit.json")))
    assert d["summary"]["response_never_above_1_over_u"]
    for row in d["rows"].values():
        sh = [row["spread_levels"][k]["gate_share"] for k in sorted(row["spread_levels"])]
        assert all(b <= a + 1e-9 for a, b in zip(sh, sh[1:]))
        assert sh[0] <= row["gate_share_on_lines"] + 1e-3

