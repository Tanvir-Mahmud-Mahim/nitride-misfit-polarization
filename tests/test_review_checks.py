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



def test_parallel_channel_at_77K_keeps_lambda_below_bare_ends():
    # a 300 K parallel channel that also conducts at 77 K raises |Lambda|, but not to bare ends;
    # a channel with one fixed mobility at both temperatures explains the 300 K excess poorly
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "shen_parallel77.json")))
    lo, hi = d["Lambda_over_bare_range"]
    assert 0.3 < lo <= hi < 0.7
    assert d["same_mobility_best"]["rms_log"] > 2 * d["frozen_channel_rms_log"]
    for r in d["refits"]:
        assert r["rms_log"] <= d["frozen_channel_rms_log"] + 1e-12


def test_two_channel_hall_split_matches_kpenvelope():
    # the Hall split of run_shen.py against kpenvelope.two_band_hall_ratio (kpenvelope >= 0.39)
    import os
    import sys
    import numpy as np
    import pytest
    kd = pytest.importorskip("kpenvelope.disorder")
    if not hasattr(kd, "two_band_hall_ratio"):
        pytest.skip("kpenvelope < 0.39")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "scripts"))
    sys.path.insert(0, os.path.join(here, "..", "src"))
    import run_shen as S
    rng = np.random.default_rng(1)
    for _ in range(200):
        n1, n2 = 10 ** rng.uniform(11.5, 13.5, 2)
        m1, m2 = 10 ** rng.uniform(1, 3.7, 2)
        nH = (n1 * m1 + n2 * m2) ** 2 / (n1 * m1 ** 2 + n2 * m2 ** 2)
        mH = (n1 * m1 ** 2 + n2 * m2 ** 2) / (n1 * m1 + n2 * m2)
        assert abs(kd.two_band_hall_ratio(n2 / (n1 + n2), m2 / m1) * (n1 + n2) / nH - 1) < 1e-9
        a, b = S.split(nH, mH, n2, m2)
        assert abs(a / n1 - 1) < 1e-9 and abs(b / m1 - 1) < 1e-9


def test_rejection_chances_cross_checked():
    # chances from labplan's noncentral chi-squared agree with SciPy; labplan's own fit, where it
    # converges, finds the same noncentrality as the direct minimisation
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "plan_rejection.json")))
    for row in d["rows"]:
        for k in ("bare ends", "neutral"):
            e = row[k]
            assert abs(e["chance"] - e["chance_scipy"]) < 1e-8
            assert abs(e["threshold"] - e["threshold_scipy"]) < 1e-8
            if e.get("labplan_noncentrality") is not None:
                assert abs(e["labplan_noncentrality"] / e["noncentrality"] - 1) < 1e-3
        assert row["bare ends"]["noncentrality"] > row["neutral"]["noncentrality"]


def test_exact_line_scattering():
    # the reflection picture reproduces the Born kernel; the exact rate never exceeds that of walls
    # reflecting every electron; bare ends would give a lower mobility than measured in the Shen
    # sample for any line geometry; in the Elwaradi sample even such walls cannot explain the drop
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "line_exact.json")))
    assert abs(d["born_check"]["relative_difference"]) < 1e-5
    for r in d["rows"]:
        assert r["rate_exact"] <= d["rate_max_all_reflected"] * (1 + 1e-6)
    for key in ("shen_77K", "shen_77K_mu2_83"):
        c = d[key]
        for g in c["geometries"].values():
            assert g["Lambda_strict_e_per_nm"] < c["Lambda_bare_e_per_nm"] / 2
            assert max(g["mobility_bare_with_reference_cm2Vs"]) < 0.75 * c["mu_cm2Vs"]
            assert g["mobility_bare_lines_only_cm2Vs"] < c["mu_cm2Vs"]
    for c in d["elwaradi_300K"].values():
        for g in c["geometries"].values():
            assert g["Lambda_strict_e_per_nm"] is None
            assert min(g["mobility_bare_with_reference_cm2Vs"]) > c["mu_cm2Vs"]


def test_nonlinear_screening_and_sign():
    # nonlinear screening reduces to the linear potential for weak lines and screens completely;
    # the reflection matches exact sech^2 wells and barriers; with nonlinear screening and the
    # thermal spread bare ends still give a lower mobility than measured in the Shen sample, the
    # drop estimate barely moves, and lines that attract electrons scatter far less than lines that
    # repel them
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "line_nonlinear.json")))
    lx = json.load(open(os.path.join(here, "..", "results", "line_exact.json")))
    assert d["check_linear_vs_run_line_exact"] < 1e-3
    assert d["check_weak_line_nonlinear_vs_linear"] < 1e-5
    assert abs(d["check_neutrality_2e_per_nm"] - 1) < 1e-6
    assert d["check_poschl_teller_wells_and_barriers"] < 1e-3
    assert d["check_reflection_vectorized"] < 1e-10
    for key in ("shen_77K", "shen_77K_mu2_83"):
        c = d[key]
        assert max(c["mobility_bare_with_reference_cm2Vs"]) < 0.75 * c["mu_cm2Vs"]
        assert c["Lambda_strict_e_per_nm"] < c["Lambda_bare_e_per_nm"] / 2
        for a, b in zip(c["Lambda_estimate_e_per_nm"], lx[key]["geometries"]["random"]["Lambda_estimate_e_per_nm"]):
            assert abs(a - b) < 0.05
    for r in d["sign_test_shen_sheet"]:
        assert r["mobility_attracting_cm2Vs"] > 100 * r["mobility_repelling_cm2Vs"]
    for c in d["elwaradi_300K"].values():
        assert c["Lambda_strict_e_per_nm"] is None


def test_strain_field_of_the_lines():
    # the strain field of each dislocation: analytic transforms and the piezoelectric potential are
    # checked; with the strain the mobility still excludes bare ends in the Shen sample, the strict
    # bound stays below the bare-end charge, and under a compressed film bound (attracting) charge
    # scatters far less than trapped (repelling) electrons
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "line_strain.json")))
    assert abs(d["check_core_charge"]["formula_e_per_nm"] - d["check_core_charge"]["numeric_e_per_nm"]) < 1e-9
    assert d["check_integration_by_parts"] < 1e-3
    assert abs(d["check_line_charge"]) < 1e-4
    assert d["check_strain_fourier_transforms"] < 2e-3
    bare = 2.645
    for c in d["shen_77K"]:
        assert max(c["mobility_bare_with_reference_cm2Vs"]) < 0.75 * d["mu_cm2Vs"]
        assert c["Lambda_strict_e_per_nm"] < 0.7 * bare
    att = [c for c in d["compressed_sign_test"] if "attract" in c["label"]][0]["rows"]
    rep = [c for c in d["compressed_sign_test"] if "repel" in c["label"]][0]["rows"]
    for a, r in zip(att, rep):
        if a["Lambda_abs_e_per_nm"] >= 0.6:
            assert a["mobility_lines_cm2Vs"] > 100 * r["mobility_lines_cm2Vs"]


def test_dft_shear_piezoelectric_constant():
    # e15 from Berry-phase DFT: the shear leaves P_y and P_z unchanged (symmetry), the two strains give
    # opposite changes, and d15 = e15 / C44 lies within 15 percent of the measured shear coefficients
    # (3.1 pm/V for GaN, 3.6 pm/V for AlN; Muensit et al. 1999)
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "dft_e15.json")))
    for m, meas in (("GaN", 3.1), ("AlN", 3.6)):
        r = d[m]
        assert abs(r["check_dPy_deta_Cm2"]) < 0.01 and abs(r["check_dPz_deta_Cm2"]) < 0.01
        pp, pm = r["plus"]["reduced_phases"]["1"], r["minus"]["reduced_phases"]["1"]
        assert abs(pp + pm) < 2e-4
        assert -0.5 < r["e15_proper_Cm2"] < -0.2
        assert abs(r["d15_pm_per_V"] / meas - 1) < 0.15


def test_anisotropic_dislocation_field():
    # Stroh's field: isotropic limit (Hirth and Lothe), Burgers circuit, glide-plane stress of an
    # orthotropic crystal, and a screw part that leaves eps_xx, eps_zz, eps_xz untouched
    import os
    import sys
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "src"))
    from nmp import stroh
    b, nu, mu = 0.3189e-9, 0.2, 100e9
    lam = 2 * mu * nu / (1 - 2 * nu)
    D = stroh.Dislocation(stroh.hex_voigt((lam + 2 * mu) * (1 + 1e-6), lam, lam, lam + 2 * mu, mu), (b, 0, 0))
    x, z = 1.3e-9, -0.7e-9
    r4 = (x ** 2 + z ** 2) ** 2
    exx = -b * z * ((3 - 2 * nu) * x ** 2 + (1 - 2 * nu) * z ** 2) / (4 * np.pi * (1 - nu) * r4)
    assert abs(D.strain(x, z)[0] / exx - 1) < 1e-4
    V = stroh.hex_voigt(390e9, 145e9, 106e9, 398e9, 105e9)
    th = np.linspace(0, 2 * np.pi, 4001)
    for bv in ((b, 0, 0), (0, 0, 0.52e-9), (0, b, 0)):
        d = stroh.Dislocation(V, bv)
        ux, uz = d.grad_u(1e-9 * np.cos(th), 1e-9 * np.sin(th))
        clos = np.trapezoid(ux * (-1e-9 * np.sin(th))[:, None] + uz * (1e-9 * np.cos(th))[:, None], th, axis=0)
        assert np.allclose(np.abs(clos), np.abs(bv), atol=1e-6 * b)
    K = stroh.edge_energy_factor_orthotropic(390e9, 106e9, 398e9, 105e9, "x")
    s = stroh.Dislocation(V, (b, 0, 0)).stress(1.7e-9, 1e-25, V)[4]
    assert abs(abs(s) / (K * b / (2 * np.pi * 1.7e-9)) - 1) < 1e-9
    sc = stroh.Dislocation(V, (0, b, 0)).strain(np.array([0.8e-9]), np.array([-0.5e-9]))
    assert max(abs(sc[0][0]), abs(sc[1][0]), abs(sc[2][0])) < 1e-12


def test_kinds_of_dislocation_and_separate_charges():
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "line_aniso.json")))
    c = d["checks"]
    assert c["isotropic_limit_vs_Hirth_Lothe"] < 1e-4 and c["burgers_circuit_closure"] < 1e-9
    assert c["glide_plane_stress_vs_closed_form"] < 1e-9 and c["fourier_transform_vs_fft"] < 2e-3
    assert c["pure_screw_potential_relative_to_edge"] < 1e-8 and c["near_isotropic_vs_run_line_strain"] < 1e-4
    assert c["charge_vs_integrated_by_parts_a_plus_c"] < 1e-3
    by = {x["label"]: x for x in d["shen_77K"]}
    # the two signs of the c part give mirror-image lines, hence the same mobility
    r1, r2 = by["a + c, c parts of random sign"], by["a + c, c parts of one sign"]
    assert all(abs(a["mobility_lines_cm2Vs"] / b["mobility_lines_cm2Vs"] - 1) < 1e-6 for a, b in zip(r1["rows"], r2["rows"]))
    for x in d["shen_77K"]:
        # bare ends stay excluded for every kind of line: below the measured 1108 cm^2/Vs
        assert max(x["mobility_bare_with_reference_cm2Vs"]) < 1108
        assert x["fraction_strict"] < 1
    # wider cores scatter less (strain-only mobility rises with the core half-width), and even 2 nm
    # cores leave bare ends excluded (checked in the loop above)
    so = [by[k]["mobility_strain_only_cm2Vs"] for k in ("a + c, c parts of random sign", "a + c, core spread over 0.3 nm",
                                                       "a + c, core spread over 1 nm", "check: a + c, core spread over 2 nm")]
    assert all(x < y for x, y in zip(so, so[1:]))
    s = json.load(open(os.path.join(here, "..", "results", "line_discrete.json")))
    assert abs(s["check_remote_limit"]) < 2e-3
    assert s["estimate_shift_fraction_of_bare_max"] < 0.05


def test_conduction_band_deformation_potentials():
    # absolute deformation potentials of the GaN conduction band (scripts/dft_defpot.py): the in-plane
    # superlattice carries no field; along c the two regions carry opposite fields of equal size; the
    # gap change along c agrees with PBE values of Yan et al. (2014), -10.3 eV, within 1 eV; the
    # conduction band moves down under tension (negative deformation potentials)
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "dft_defpot.json")))
    xx = d["a_ct"]["+0.020"]["superlattice"]
    assert abs(xx["field_A_eV_per_A"]) < 2e-3 and abs(xx["field_B_eV_per_A"]) < 2e-3
    for k in ("+0.020", "-0.020"):
        sl = d["a_cz"][k]["superlattice"]
        assert abs(sl["field_A_eV_per_A"] + sl["field_B_eV_per_A"]) < 0.1 * abs(sl["field_A_eV_per_A"])
    assert abs(d["a_cz"]["+0.020"]["gap_change"] / 0.02 + 10.3) < 1.0
    assert -4.0 < d["a_cz"]["a_c_eV"] < 0 and -7.0 < d["a_ct"]["a_c_eV"] < -3.0
    if "a_ct_check_n3" in d:
        # layers 1.5 times thicker move a_ct by about 0.7 eV
        assert abs(d["a_ct_check_n3"]["a_c_eV"] - d["a_ct"]["a_c_eV"]) < 1.0
        assert -6.0 < d["a_ct_check_n3"]["a_c_eV"] < -3.0
    pb = os.path.join(here, "..", "results", "dft_defpot_best.json")
    if os.path.exists(pb):
        # convergence (scripts/dft_defpot_best.py): along c, four-cell layers and coarser settings change
        # a_cz by less than 0.1 eV; in the plane the best estimate lies inside its range, the line-up
        # moves less from three to four cells than from two to three, the k mesh and cutoff matter less
        # than the thickness, and the one-sign four-cell value is the larger-magnitude end of the range
        b = json.load(open(pb))
        assert all(abs(v - b["a_cz"]) < 0.1 for v in b["a_cz_checks"].values())
        lo, hi = b["a_ct_range"]
        assert hi <= b["a_ct"] <= lo < 0
        p = b["a_ct_parts"]
        assert p["thickness, three to four cells"] < p["thickness, two to four cells"] - p["thickness, three to four cells"]
        assert abs(p["k mesh (1,2,3) to (2,3,4)"]) < 0.5 * p["thickness, two to four cells"]
        assert abs(p["cutoff 40 to 30 Ry, two-cell layers"]) < 0.05
        if "a_ct_four_cell_both_signs" in b:
            # both signs with four-cell layers: the larger-magnitude end is that value itself, and the
            # estimate from two-cell layers (thickness change taken as odd in the strain) agrees within 0.5 eV
            assert abs(hi - b["a_ct"]) < 1e-9
            assert abs(b["a_ct_estimate_from_two_cell_layers"] - b["a_ct"]) < 0.5
        else:
            assert abs(hi - p["one sign, four-cell layers, 30 Ry, k (1,2,3)"]) < 1e-9


def test_core_spread_is_a_lorentzian_convolution():
    # spreading the Burgers vector along x with a Lorentzian of half-width zeta multiplies the Fourier
    # transform of every strain component by exp(-|q| zeta): check against a direct convolution in real
    # space of the Stroh field of an a + c dislocation, evaluated 3 nm below the interface
    import os
    import sys
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "src"))
    from nmp import stroh
    V = stroh.hex_voigt(390e9, 145e9, 106e9, 398e9, 105e9)
    D = stroh.Dislocation(V, (0.3189e-9, 0.0, 0.5185e-9))
    z, zeta = -3e-9, 1e-9
    x = np.linspace(-400e-9, 400e-9, 2 ** 16, endpoint=False)
    dx = x[1] - x[0]
    exx = D.strain(x, np.full_like(x, z))[0]
    lor = (zeta / np.pi) / (x ** 2 + zeta ** 2)
    conv = np.real(np.fft.ifft(np.fft.fft(exx) * np.fft.fft(np.fft.ifftshift(lor)) * dx))
    for q in (2e8, 6e8, 1.2e9):
        ft_conv = np.sum(conv * np.exp(-1j * q * x)) * dx
        ft_raw = np.sum(exx * np.exp(-1j * q * x)) * dx
        ft_ana = D.strain_q(np.array([q]), np.array([z]))[0][0]
        # the convolution multiplies the (numerical) transform by exp(-q zeta) ...
        assert abs(ft_conv - ft_raw * np.exp(-q * zeta)) < 5e-3 * abs(ft_raw)
        # ... and the analytic transform matches it to the accuracy of the truncated grid
        assert abs(ft_conv - ft_ana * np.exp(-q * zeta)) < 3e-2 * abs(ft_ana)


def test_peierls_nabarro_core_width():
    # Peierls-Nabarro half-widths d/2 to d/(2(1-nu)) for the basal and pyramidal glide planes of GaN:
    # plane spacings agree with the reciprocal lattice, nu of the Voigt average lies in 0.2 to 0.3, and
    # the widths stay below the 0.3 nm of the compact-core mobility case
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    w = json.load(open(os.path.join(here, "..", "results", "core_width.json")))
    assert w["check_spacing_reciprocal_nm"] < 1e-9
    assert 0.2 < w["poisson_ratio"] < 0.3
    assert abs(w["planes"]["basal (0001), between Ga-N double layers"]["d_nm"] - 0.5185 / 2) < 1e-9
    assert 0.05 < w["zeta_min_nm"] < w["zeta_max_nm"] < 0.3


def test_crack_share_of_relaxation():
    # if a share phi of the measured relaxation came from cracks: the density estimate scales as
    # 1/(1 - phi); phi = 0 reproduces the line results; at the largest phi for which bare ends stay
    # excluded, bare ends give just the measured mobility
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    c = json.load(open(os.path.join(here, "..", "results", "crack_share.json")))
    d0, d2 = c["density"][0], c["density"][2]
    assert abs(d2["fraction_of_bare"] * (1 - d2["phi"]) - d0["fraction_of_bare"]) < 1e-12
    assert c["check_phi0"] < 1e-4
    a = json.load(open(os.path.join(here, "..", "results", "line_aniso.json")))
    by = {x["label"]: x for x in a["shen_77K"]}
    row = [r for r in c["mobility"] if r["label"] == "a + c, c parts of random sign"][0]
    mb = by["a + c, c parts of random sign"]["rows"][-1]["mobility_lines_cm2Vs"]
    p = row["phi_max_bare_excluded"]
    mu = max(1 / ((1 - p) / mb + 1 / mr) for mr in a["mu_ref_cm2Vs"])
    assert abs(mu - a["mu_cm2Vs"]) < 1.0
    assert 0.3 < c["phi_max_bare_excluded_min"] < 0.5


def test_gan_template_strain():
    # Shen et al. define the relaxation from the measured lattice constants of both layers, so a
    # compressed GaN under the barriers leaves the misfit the dislocations take up, and the estimate,
    # unchanged; counting R from the mismatch to the compressed GaN instead would raise it
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    g = json.load(open(os.path.join(here, "..", "results", "gan_strain.json")))
    assert g["check_e0_vs_uncertainty_fit"] < 1e-6
    assert g["max_change_of_fraction_with_shen_definition"] < 1e-6
    for c in g["cases"]:
        if c["definition"] == "Shen definition":
            # relaxation counted from the coherent strain: R' eps_c(e_s) = R eps_c(0)
            assert abs(c["R_scale"] * c["eps_c"] - g["eps_c_relaxed_GaN"]) < 1e-12
    alt = [c for c in g["cases"] if c["definition"] != "Shen definition"][0]
    assert alt["fraction_of_bare"] > g["cases"][0]["fraction_of_bare"] + 0.1
    assert -0.0014 < g["kisielowski_strain"] < -0.0011


def test_depth_profile():
    # a doped barrier with free electrons screens what lies above them, so the 2DEG feels only the
    # relaxation next to the interface; an undoped one follows the thickness average of the relaxation
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "depth_profile.json")))
    assert d["check_vs_uncertainty_fit"] < 1e-9
    assert all(v["free_electrons_from_nm"] < 20 for v in d["free_electrons_start"].values())
    assert d["upper_over_lower_sensitivity"] < 0.01
    lo, un = d["change_with_lower_relaxation_1e13"], d["change_with_uniform_relaxation_1e13"]
    for k in lo:
        assert abs(lo[k] - un[k]) < 0.01 * abs(un[k])
    fr = [x["fraction_of_bare"] for x in sorted(d["fits"], key=lambda x: x["R_near_interface"])]
    assert all(a > b for a, b in zip(fr, fr[1:]))
    nd = d["relaxation_needed_near_interface"]
    assert nd["neutral lines"]["R_needed"] is None and nd["neutral lines"]["n_at_R1_1e13"] > d["n_measured_1e13"]
    assert 0.3 < nd["bare ends"]["R_needed"] < 0.78
    assert d["undoped_85nm"]["largest_difference_over_relaxation_change"] < 0.05


def test_tan2005_cross_check():
    # Tan et al. (2005) quote the 77 K density and mobility of the relaxed Shen sample
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "data", "shen2000_fig2_digitized.json")))
    i = d["thickness_nm"].index(100)
    t = d["cross_check_tan2005"]
    assert abs(d["ns_77K_1e13cm2"][i] / t["ns_77K_1e13cm2"] - 1) < 0.02
    assert abs(d["mu_77K_cm2Vs"][i] / t["mu_77K_cm2Vs_about"] - 1) < 0.05


def test_interface_dislocations_relax_every_height_equally():
    # the in-plane strain of a periodic row of edge dislocations, averaged along the row, is the same
    # at every height on one side of the row and jumps by b / p across it (isotropic Volterra field,
    # infinite medium): the 2DEG next to the interface and an X-ray average see the same relaxation
    import numpy as np
    b, p, nu = 0.32, 110.0, 0.26

    def ux(x, y):
        th = np.arctan2(y, x)
        return b / (2 * np.pi) * (th + np.sin(2 * th) / (4 * (1 - nu)))

    def mean_exx(y, n=20000):
        k = np.arange(-n, n + 1)
        # u_x(p/2) - u_x(-p/2), summed over the row, divided by p
        return (ux(p / 2 - k * p, y) - ux(-p / 2 - k * p, y)).sum() / p

    above = [mean_exx(y) for y in (1.0, 10.0, 50.0, 100.0)]
    below = [mean_exx(-y) for y in (1.0, 10.0, 50.0, 100.0)]
    assert max(above) - min(above) < 1e-3 * b / p
    assert max(below) - min(below) < 1e-3 * b / p
    assert abs(abs(above[0] - below[0]) - b / p) < 1e-3 * b / p


def test_depth_profile_frozen_donors():
    # with donors 20 or 60 meV deep, partly filled at 77 K, the barrier still screens from a few nm up
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(here, "..", "results", "depth_profile.json")))["donor_depth_check"]
    for v in d.values():
        assert v["neutral_donors_from_nm"] < 15
        assert v["upper_over_lower_sensitivity"] < 0.01


def test_crack_spacing():
    # channel-crack relief: the dilute limit 2 (1 + nu) 1.98 h / H, and closer cracks for a lower r1
    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    c = json.load(open(os.path.join(here, "..", "results", "crack_spacing.json")))
    assert c["check_isolated_limit"] < 0.01 and c["check_dilute_formula"] < 1e-6
    cs = c["cases"]
    assert cs["density needs for bare ends"]["spacing_one_family_um"] < cs["mobility limit for bare ends"]["spacing_one_family_um"] \
        < cs["r1 = 0.6"]["spacing_one_family_um"]
    for v in cs.values():
        assert abs(v["spacing_three_families_um"] / v["spacing_one_family_um"] - 1.5) < 0.05


def test_mobility_floor():
    # scattering the relaxed sample cannot avoid: the acoustic part agrees with the Fang-Howard
    # formula (3 m Xi^2 kT b / (16 rho v^2 hbar^3)) within 30 percent, the floor stays far above the
    # strained samples' measured mobility, and bare ends would need more cleaning than roughness allows
    import numpy as np
    c = json.load(open(os.path.join(ROOT, "results", "mobility_floor.json")))
    assert c["check_floor_below_measured_scattering_strained"]
    s = c["samples"]["100"]
    hb, m, eps = 1.054571817e-34, 0.2 * 9.1093837e-31, 10.4 * 8.8541878128e-12
    n = s["ns_1e13cm2"] * 1e17
    b = (33 * m * QE ** 2 * n / (8 * eps * hb ** 2)) ** (1 / 3)
    rate = 3 * m * (8.3 * QE) ** 2 * 1.380649e-23 * 77 * b / (16 * 6150 * 6560 ** 2 * hb ** 3)
    mu_fh = QE / (m * rate) * 1e4
    assert abs(s["mobility_by_mechanism_cm2Vs"]["acoustic, Xi = 8.3 eV"] / mu_fh - 1) < 0.3
    assert c["factor_cleaner_needed"][0] > c["roughness_drop_factor_max"]
    assert max(c["bare_ends_best_case_cm2Vs"]) < c["target_cm2Vs"] < s["mu_measured_cm2Vs"]
    assert np.isclose(c["target_cm2Vs"], 0.9 * s["mu_measured_cm2Vs"])


def test_hall_check():
    # Hall factor of mirror-reflecting line networks: exactly 1 for isotropic scattering and one family,
    # within 3 percent of 1 otherwise; small energy-spread correction; bounded effect on the estimate
    c = json.load(open(os.path.join(ROOT, "results", "hall_check.json")))
    assert abs(c["check_isotropic"] - 1) < 1e-4
    assert abs(c["anisotropy"]["one family"]["with_other_scattering"] - 1) < 1e-4
    for v in c["anisotropy"].values():
        assert 0.97 < v["lines_only"] <= 1.0001 and 0.99 < v["with_other_scattering"] <= 1.0001
    assert 1.0 < c["thermal_factor_relaxed"] < 1.01
    for s in c["subbands"].values():
        assert 0.05 < s["second_subband_share"] < 0.2
        assert s["hall_over_true_mu2_over_mu1_0.3"] < s["hall_over_true_mu2_over_mu1_0.5"] <= 1.0 + 1e-12
    assert -0.02 < c["fraction_shift_range"][0] <= c["fraction_shift_range"][1] < 0.1


def test_pyroelectric_bound():
    # a generous 10 uC/(m^2 K) AlN-GaN difference changes the Al0.22Ga0.78N/GaN charge between 300 and 77 K
    # by about 3e11 cm^-2, at least ten times less than the density changes the Hall data show
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    pyro = 0.22 * 10e-6 * 223 / QE * 1e-4
    assert 2.5e11 < pyro < 3.5e11
    dn = [a - b for a, b in zip(data["ns_300K_1e13cm2"][:4], data["ns_77K_1e13cm2"][:4])]
    assert min(dn) * 1e13 > 10 * pyro
