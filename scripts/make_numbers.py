"""Write paper/numbers.tex: every number quoted in the Letter and the
Supplemental Material that comes from a calculation, read from results/*.json,
so that the text cannot drift from the results.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from nmp import materials as M, polarization as PZ  # noqa: E402

ROOT = os.path.join(HERE, "..")
R = os.path.join(ROOT, "results")
QE = 1.602176634e-19


def J(n):
    return json.load(open(os.path.join(R, n)))


def f(x, n=2):
    s = ("%." + str(n) + "f") % round(float(x), 6)
    return s.replace("-", "-") if not s.startswith("-") else "-" + s[1:]


def main():
    out = {}
    pol, bulk = J("dft_polarization.json"), J("dft_bulk.json")
    for m in ("AlN", "GaN"):
        p = pol[m]
        a = bulk[m + "_ecut70"]["a"]
        pzb_f = p["zb"]["P_mod_Q"] / p["zb"]["quantum"] * p["quantum_Cm2"]
        out["PH" + m] = f(p["P_H"], 3)
        out["PZB" + m] = f(p["P_H"] - 0.75 * p["quantum_Cm2"], 3)
        out["e" + m] = f(p["e31_proper"], 3)
        out["eI" + m] = f(p["e31_improper_H"], 3)
        out["eT" + m] = f(p["e33"], 3)
        out["C" + m] = f(p["C13_over_C33"], 3)
        out["Q" + m] = f(p["quantum_Cm2"], 3)
        out["ZB" + m] = f(p["zb"]["P_mod_Q"], 4)
        out["ZBratio" + m] = f(p["zb"]["P_mod_Q"] / p["zb"]["quantum"], 4)
        out["PfZB" + m] = f(0.75 * p["quantum_Cm2"], 4)
        out["GapMin" + m] = f(p["min_gap_on_path_eV"], 1)
        out["a" + m] = f(a, 4)
        out["c" + m] = f(bulk[m + "_ecut70"]["c"], 4)
        out["u" + m] = f(bulk[m + "_ecut70"]["u"], 4)
        out["aConv" + m] = f(100 * abs(bulk[m + "_ecut80"]["a"] / a - 1), 2)
    if os.path.exists(os.path.join(R, "dft_slab.json")):
        s = J("dft_slab.json")
        for m in ("AlN", "GaN"):
            sig = s[m]["sigma_from_field_Cm2"]
            out["SlabSig" + m] = f(sig[-1], 3)
            out["SlabSigSix" + m] = f(sig[0], 3)   # thinner slab (first size)
            out["EpsInf" + m] = f(s[m]["eps_inf"]["eps_zz"], 2)
            out["SlabDiff" + m] = f(abs(sig[-1] - sig[0]), 3)
        out["SlabGapMin"] = f(min(r["gap_eV"] for m in ("AlN", "GaN") for r in s[m]["slabs"]), 1)
    # AlGaN line-charge limits (300 K lattice constants)
    d = M.dft()
    bar = M.algan(0.22, 300.0, d)
    b = bar["a"] * 1e-10
    out["LamBulkAlGaN"] = f(bar["P_H"] * b / QE * 1e-9, 2)
    out["LamECRAlGaN"] = f(abs(bar["P_H"] - PZ.p_zb_formal(bar["a"])) * b / QE * 1e-9, 2)
    # Shen analysis
    sh = J("shen_analysis.json")
    b0 = sh["baseline"]["77K_mu2_0"]
    pr = b0["predictions_t100"]
    out["MeasSeventySeven"] = f(b0["samples"][-1]["n2DEG_from_data"] / 1e13, 2)
    out["PredBulkSeventySeven"] = f(pr["bulk-terminated (H, improper)"]["n2DEG_model"] / 1e13, 2)
    out["PredNeutralSeventySeven"] = f(pr["neutral lines"]["n2DEG_model"] / 1e13, 2)
    out["PredECRSeventySeven"] = f(pr["electron counting"]["n2DEG_model"] / 1e13, 2)
    out["CohSeventySeven"] = f(b0["coherent_t100"]["n2DEG_model"] / 1e13, 2)
    out["OverNeutral"] = "%d" % round(100 * (pr["neutral lines"]["n2DEG_model"] /
                                             b0["samples"][-1]["n2DEG_from_data"] - 1))
    out["DsigSeventySeven"] = f(b0["dsig_cm2"] / 1e12, 1)
    out["RmsSeventySeven"] = "%d" % round(100 * b0["rms_log_misfit_pseudomorphic"])
    out["LamFitSeventySeven"] = f(b0["Lambda_fit_e_per_nm"], 2)
    out["MuRelaxSeventySeven"] = "%d" % round(b0["mobility"]["mu2DEG_relaxed"])
    out["LamMobStrictBase"] = f(b0["mobility"]["Lambda_strict_upper_bound_e_per_nm"], 2)
    out["LamMobEst"] = f(np.mean(b0["mobility"]["Lambda_estimate_range"]), 1)
    lb = abs(pr["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
    out["ScatFactor"] = "%.0f" % np.floor((lb / b0["mobility"]["Lambda_strict_upper_bound_e_per_nm"]) ** 2)
    fits, nocal, stricts, ests = [], [], [], []
    for key in ("77K_mu2_0", "77K_mu2_83"):
        bb = sh["baseline"][key]
        fits += [abs(x) for x in bb["Lambda_fit_range_over_phi_grid"]]
        stricts.append(bb["mobility"]["Lambda_strict_upper_bound_e_per_nm"])
        ests += bb["mobility"]["Lambda_estimate_range"]
        for k, v in sh["sensitivity"].items():
            if k.startswith(key + "/"):
                if k.endswith("no_offset_calibration"):
                    nocal.append(abs(v["Lambda_fit_e_per_nm"]))
                elif v["Lambda_fit_e_per_nm"] is not None:
                    fits.append(abs(v["Lambda_fit_e_per_nm"]))
                stricts.append(v["Lambda_strict_upper_bound_e_per_nm"])
                ests += v["Lambda_estimate_range"]
    if os.path.exists(os.path.join(R, "shen_donor_check.json")):      # donor freeze-out test
        fits += [abs(v["Lambda_fit_e_per_nm"]) for c in J("shen_donor_check.json")["cases"].values()
                 for k, v in c.items() if k.startswith("Ed_")]
    out["LamFitLo"] = f(min(fits), 1)
    out["LamFitHi"] = f(max(fits), 1)
    out["LamFitNoCalLo"] = f(min(nocal), 1)
    out["LamFitNoCalHi"] = f(max(nocal), 1)
    out["LamMobStrictLo"] = f(min(stricts), 2)
    out["LamMobStrict"] = f(max(stricts), 2)
    out["LamMobEstLo"] = f(min(ests), 1)
    out["LamMobEstHi"] = f(max(ests), 1)
    b8 = sh["baseline"]["77K_mu2_83"]
    out["LamFitParallel"] = f(b8["Lambda_fit_e_per_nm"], 2)
    out["LamMobStrictParallel"] = f(b8["mobility"]["Lambda_strict_upper_bound_e_per_nm"], 2)
    out["MeasParallel"] = f(b8["samples"][-1]["n2DEG_from_data"] / 1e13, 2)
    out["RSevFiveFit"] = f(b0["R_needed_t75"]["fitted line charge"], 2)
    out["RSevFiveNeutral"] = f(b0["R_needed_t75"]["neutral lines"], 2)
    out["RSevFiveBulk"] = f(b0["R_needed_t75"]["bulk-terminated (H, improper)"], 2)
    out["LamFitPhiLo"] = f(abs(max(b0["Lambda_fit_range_over_phi_grid"])), 2)
    out["LamFitPhiHi"] = f(abs(min(b0["Lambda_fit_range_over_phi_grid"])), 2)
    b3 = sh["baseline"]["300K_mu2_83"]
    out["LamFitThreeHundred"] = f(b3["Lambda_fit_e_per_nm"], 1)
    out["LamMobThreeHundred"] = f(b3["mobility"]["Lambda_strict_upper_bound_e_per_nm"], 1)
    t300 = [abs(v["Lambda_fit_e_per_nm"]) for k, v in sh["sensitivity"].items()
            if k.startswith("300K") and v["Lambda_fit_e_per_nm"] is not None]
    out["LamFitThreeHundredLo"] = f(min(t300), 1)
    out["LamFitThreeHundredHi"] = f(max(t300), 1)
    lec = pr["electron counting"]["Lambda_e_per_nm"]
    lfit = b0["Lambda_fit_e_per_nm"]
    lbt = pr["bulk-terminated (H, improper)"]["Lambda_e_per_nm"]
    out["CompFrac"] = "%d" % round(100 * (lfit - lbt) / (lec - lbt))
    out["CompFracLo"] = "%d" % round(100 * (-float(out["LamFitHi"]) - lbt) / (lec - lbt))
    out["CompFracHi"] = "%d" % round(100 * (-float(out["LamFitLo"]) - lbt) / (lec - lbt))
    # Wang et al. example: AlN half relaxed on GaN
    aln = M.algan(1.0, 300.0, d)
    gan = M.algan(0.0, 300.0, d)
    eps_c = (gan["a"] - aln["a"]) / aln["a"]
    lim = PZ.line_charge_limits(aln, eps_c)
    s0 = PZ.sigma_decomposed(aln, gan, 0.5, 0.0)
    out["WangBulk"] = f(PZ.to_cm2(PZ.sigma_decomposed(aln, gan, 0.5, lim["bulk-terminated"]) - s0) / 1e13, 2)
    out["WangECR"] = f(PZ.to_cm2(PZ.sigma_decomposed(aln, gan, 0.5, lim["electron counting"]) - s0) / 1e13, 2)
    frac = (lfit - lbt) / (lec - lbt)
    lam_w = lim["bulk-terminated"] + frac * (lim["electron counting"] - lim["bulk-terminated"])
    out["WangFit"] = f(PZ.to_cm2(PZ.sigma_decomposed(aln, gan, 0.5, lam_w) - s0) / 1e13, 2)
    assert float(out["WangBulk"]) < 0 and float(out["WangFit"]) < 0
    out["WangBulkAbs"], out["WangFitAbs"] = out["WangBulk"].lstrip("-"), out["WangFit"].lstrip("-")
    # GaN/AlN hole gas
    if os.path.exists(os.path.join(R, "prb_link.json")):
        L = J("prb_link.json")
        key = "misfit + threading lines, mu_q_H = 95.0"
        out["RelaxBulk"] = f(100 * L["cases"]["bulk-terminated (H, improper)"]["fits"][key]["relaxed_fraction"], 1)
        out["RelaxShen"] = f(100 * L["cases"]["Shen et al., largest strict mobility bound"]["fits"][key]
                             ["relaxed_fraction"], 1)
        dps = [abs(v["fits"][k]["delta_relative_to_measured_density"]) for v in L["cases"].values()
               for k in v["fits"] if v["fits"][k]["possible"]]
        out["DpsMax"] = "%d" % np.ceil(100 * max(dps))
    extra(out)
    if os.path.exists(os.path.join(R, "trapped_limit.json")):     # electrons trapped on the lines
        T = J("trapped_limit.json")["summary"]
        out["TrapDepthLo"], out["TrapDepthHi"] = f(T["depth_central_eV"][0], 1), f(T["depth_central_eV"][1], 1)
        out["TrapDepthSdLo"], out["TrapDepthSdHi"] = f(T["depth_1sd_eV"][0], 1), f(T["depth_1sd_eV"][1], 1)
        U = [v["u_eV_per_e_per_nm"] for v in J("trapped_limit.json")["rows"].values()]
        out["TrapULo"], out["TrapUHi"] = f(min(U), 1), f(max(U), 1)
        out["GateShareLo"], out["GateShareHi"] = "%d" % round(100 * T["gate_share"][0]), "%d" % round(100 * T["gate_share"][1])
        out["GateShareSpreadLo"] = "%d" % round(100 * T["gate_share_spread_0.4eV"][0])
    if os.path.exists(os.path.join(R, "mondal_relaxation.json")):   # AlN/GaN series of Mondal et al.
        Mo = J("mondal_relaxation.json")
        fac = lambda k: [Mo["cases"][c]["factor"][k] for c in ("PBEsol", "HSE")]  # noqa: E731
        out["MoFacNeutLo"], out["MoFacNeutHi"] = f(min(fac("neutral")), 1), f(max(fac("neutral")), 1)
        out["MoFacShenLo"], out["MoFacShenHi"] = f(min(fac("Shen fraction")), 1), f(max(fac("Shen fraction")), 1)
        out["MoRappMax"] = f(Mo["r_app"][-1], 2)
        rn = [Mo["cases"][c]["as_reported"]["neutral"][-1] for c in ("PBEsol", "HSE")]
        ro = [Mo["cases"][c]["offset_3nm_removed"]["neutral"][-1] for c in ("PBEsol", "HSE")]
        out["MoNeutEighteen"] = f(sum(rn) / 2, 2)
        out["MoNeutEighteenOff"] = f(sum(ro) / 2, 2)
        ers = [v["f_err_from_r_0.05"] for c in ("PBEsol", "HSE")
               for v in Mo["cases"][c]["xray_test_18nm_offset_removed"].values()]
        out["MoFerrLo"], out["MoFerrHi"] = f(min(ers), 2), f(max(ers), 2)
        oh = Mo["cases"]["HSE"]["offset_3nm_removed"]
        out["MoOffBare"], out["MoOffShen"], out["MoOffNeut"] = (f(oh[k][-1], 2) for k in
                                                               ("bare ends", "Shen fraction", "neutral"))
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    with open(os.path.join(ROOT, "paper", "numbers.tex"), "w") as fh:
        fh.write("% generated by scripts/make_numbers.py from results/*.json; do not edit\n")
        for k, v in sorted(out.items()):
            fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print(json.dumps(out, indent=1))


def extra(out):
    """Numbers from the analyses added in the second revision."""
    sh = J("shen_analysis.json")
    data = json.load(open(os.path.join(ROOT, "data", "shen2000_fig2_digitized.json")))
    r = np.array(data["ns_300K_1e13cm2"]) / np.array(data["ns_77K_1e13cm2"])
    out["RatioStrainedLo"], out["RatioStrainedHi"] = f(min(r[:4]), 2), f(max(r[:4]), 2)
    out["RatioRelaxLo"], out["RatioRelaxHi"] = f(min(r[4:]), 2), f(max(r[4:]), 2)
    # pyroelectric bound: a generous 10 uC/(m^2 K) difference between AlN and GaN (measured coefficients are a
    # few uC/(m^2 K), about 3 for AlN on SiC, Gavrilov et al., Tech. Phys. Lett. 44, 709 (2018)) changes the
    # Al0.22Ga0.78N/GaN interface charge between 300 and 77 K by at most x * 10e-6 * 223 C/m^2
    dn = np.array(data["ns_300K_1e13cm2"][:4]) - np.array(data["ns_77K_1e13cm2"][:4])
    pyro = 0.22 * 10e-6 * (300 - 77) / 1.602176634e-19 * 1e-4            # cm^-2
    out["PyroMax"] = f(pyro / 1e11, 0)
    out["PyroObsLo"] = f(min(dn) * 1e13 / 1e12, 1)
    out["PyroRatio"] = "%d" % math.floor(min(dn) * 1e13 / pyro)
    if os.path.exists(os.path.join(R, "shen_uncertainty.json")):
        U = J("shen_uncertainty.json")
        b = U["phi"]["0.5"]["fit_B"]
        out["LamLP"] = f(b["values"]["Lambda_e_per_nm"], 2)
        out["LamLPsig"] = f(b["sigma"]["Lambda_e_per_nm"], 2)
        out["FracLP"] = f(b["fraction_of_bulk"], 2)
        out["FracLPsig"] = f(b["fraction_sigma"], 2)
        out["NeutralSig"] = f(b["fraction_of_bulk"] / b["fraction_sigma"], 1)
        out["BulkSig"] = f((1 - b["fraction_of_bulk"]) / b["fraction_sigma"], 1)
        out["ScatterLP"] = f(U["phi"]["0.5"]["fit_A"]["residual_sd_1e12"], 1)
        out["PvalLP"] = f(b["goodness"]["p_value"], 2)
        fr = [v["fit_B"]["fraction_of_bulk"] for v in U["phi"].values()]
        out["FracLPLo"], out["FracLPHi"] = f(min(fr), 2), f(max(fr), 2)
        bs = [(1 - v["fit_B"]["fraction_of_bulk"]) / v["fit_B"]["fraction_sigma"] for v in U["phi"].values()]
        ns = [v["fit_B"]["fraction_of_bulk"] / v["fit_B"]["fraction_sigma"] for v in U["phi"].values()]
        out["BulkSigLo"], out["NeutralSigHi"] = f(min(bs), 1), f(max(ns), 1)
    if os.path.exists(os.path.join(R, "shen_300K.json")):
        C = J("shen_300K.json")
        out["NoChanRms"] = "%d" % round(100 * C["no_channel_rms_log"])
        out["ChanRms"] = "%d" % round(100 * C["best"]["rms_log"])
        out["ChanN"] = f(C["best"]["n_p_cm2"] / 1e12, 1)
        out["ChanMu"] = "%d" % (10 * round(C["best"]["mu_p_cm2Vs"] / 10))
        out["ChanBarrierRms"] = "%d" % round(100 * C["with_model_barrier_channel"]["best"]["rms_log"])
        if "analysis_300K_channel_removed" in C:
            a = C["analysis_300K_channel_removed"]
            out["LamChanRemoved"] = f(a["Lambda_fit_e_per_nm"], 2)
            out["MuChanRemoved"] = "%d" % round(a["mobility"]["mu2DEG_relaxed"])
            out["LamMobChanRemoved"] = f(a["mobility"]["Lambda_strict_upper_bound_e_per_nm"], 1)
            out["LamMobEstChanRemoved"] = f(min(a["mobility"]["Lambda_estimate_range"]), 1)
    if os.path.exists(os.path.join(R, "shen_parallel77.json")):          # 300 K channel also at 77 K
        P7 = J("shen_parallel77.json")
        out["ParSameMuRms"] = "%d" % round(100 * P7["same_mobility_best"]["rms_log"])
        out["ParLamLo"], out["ParLamHi"] = f(P7["Lambda_over_bare_range"][0], 2), f(P7["Lambda_over_bare_range"][1], 2)
        out["ParMuLo"] = "%d" % (10 * round(P7["mu_77_range_cm2Vs"][0] / 10))
        out["ParMuHi"] = "%d" % (10 * round(P7["mu_77_range_cm2Vs"][1] / 10))
        out["ParRelaxCorrLo"] = f(P7["relaxed_77K_correction_range"][0], 2)
    if os.path.exists(os.path.join(R, "line_exact.json")):              # line scattering beyond Born
        LX = J("line_exact.json")
        out["ExBornCheck"] = "%.0e" % abs(LX["born_check"]["relative_difference"])
        cases = [LX[k] for k in ("shen_77K", "shen_77K_mu2_83") if k in LX]
        gs = [g for c in cases for g in c["geometries"].values()]
        out["ExStrictLo"] = f(min(g["Lambda_strict_e_per_nm"] for g in gs), 2)
        out["ExStrictHi"] = f(max(g["Lambda_strict_e_per_nm"] for g in gs), 2)
        ests = [e for g in gs for e in g["Lambda_estimate_e_per_nm"]]
        out["ExEstLo"], out["ExEstHi"] = f(min(ests), 2), f(max(ests), 2)
        out["ExMuBareLinesLo"] = "%d" % (10 * round(min(g["mobility_bare_lines_only_cm2Vs"] for g in gs) / 10))
        out["ExMuBareLinesHi"] = "%d" % (10 * round(max(g["mobility_bare_lines_only_cm2Vs"] for g in gs) / 10))
        mb = [x for g in gs for x in g["mobility_bare_with_reference_cm2Vs"]]
        out["ExMuBareRefLo"] = "%d" % (10 * round(min(mb) / 10))
        out["ExMuBareRefHi"] = "%d" % (10 * round(max(mb) / 10))
        out["ExMuMeasLo"] = "%d" % round(min(c["mu_cm2Vs"] for c in cases))
        out["ExMuMeasHi"] = "%d" % round(max(c["mu_cm2Vs"] for c in cases))
        out["ExMuMax"] = "%d" % (10 * round(LX["mobility_max_all_reflected_cm2Vs"] / 10))
        rows = LX["rows"]
        sat = [r["Lambda_e_per_nm"] for r in rows if r["rate_exact"] >= 0.99 * LX["rate_max_all_reflected"]]
        out["ExSatLam"] = f(min(sat), 2)
        r1 = [r for r in rows if abs(r["Lambda_e_per_nm"] - 0.5) < 1e-9][0]
        out["ExBornUnderHalf"] = f(r1["rate_exact"] / r1["rate_born"], 1)
        rb = [r for r in rows if abs(r["Lambda_e_per_nm"] - 2.65) < 1e-9][0]
        out["ExBornOverBare"] = "%d" % round(rb["rate_born"] / rb["rate_exact"])
        el = [g for c in LX.get("elwaradi_300K", {}).values() for g in c["geometries"].values()]
        if el:
            out["ExElwBareLo"] = "%d" % (10 * round(min(x for g in el for x in g["mobility_bare_with_reference_cm2Vs"]) / 10))
            out["ExElwBareHi"] = "%d" % (10 * round(max(x for g in el for x in g["mobility_bare_with_reference_cm2Vs"]) / 10))
            out["ExElwLinesLo"] = "%d" % (100 * round(min(g["mobility_bare_lines_only_cm2Vs"] for g in el) / 100))
    if os.path.exists(os.path.join(R, "line_nonlinear.json")):          # nonlinear screening, thermal spread
        NL = J("line_nonlinear.json")
        LX = J("line_exact.json")
        ncs = [NL[k] for k in ("shen_77K", "shen_77K_mu2_83")]
        out["NlStrictLo"] = f(min(c["Lambda_strict_e_per_nm"] for c in ncs), 2)
        out["NlStrictHi"] = f(max(c["Lambda_strict_e_per_nm"] for c in ncs), 2)
        nest = [e for c in ncs for e in c["Lambda_estimate_e_per_nm"]]
        out["NlEstLo"], out["NlEstHi"] = f(min(nest), 2), f(max(nest), 2)
        # largest change of the drop estimate against the linear, T = 0 result (random lines)
        shift = max(abs(a - b) for k in ("shen_77K", "shen_77K_mu2_83")
                    for a, b in zip(NL[k]["Lambda_estimate_e_per_nm"],
                                    LX[k]["geometries"]["random"]["Lambda_estimate_e_per_nm"]))
        out["NlEstShift"] = f(math.ceil(shift * 100) / 100, 2)
        nmb = [x for c in ncs for x in c["mobility_bare_with_reference_cm2Vs"]]
        out["NlMuBareRefLo"] = "%d" % (10 * round(min(nmb) / 10))
        out["NlMuBareRefHi"] = "%d" % (10 * round(max(nmb) / 10))
        rb = [r for r in NL["shen_77K"]["rows"] if abs(r["Lambda_e_per_nm"] - 2.65) < 1e-9][0]
        out["NlStripBare"] = "%d" % round(rb["strip_below_half_density_nm"])
        out["NlCheckLin"] = "%.0e" % NL["check_linear_vs_run_line_exact"]
        out["NlCheckPT"] = "%.0e" % NL["check_poschl_teller_wells_and_barriers"]
        st = [r for r in NL["sign_test_shen_sheet"] if abs(r["Lambda_abs_e_per_nm"] - 0.84) < 1e-9][0]
        out["SignRep"] = "%d" % (10 * round(st["mobility_repelling_cm2Vs"] / 10))
        out["SignAttMillion"] = "%d" % math.floor(min(r["mobility_attracting_cm2Vs"]
                                                     for r in NL["sign_test_shen_sheet"]) / 1e6)
        out["SignRatioMin"] = "%d" % (10 * math.floor(min(r["mobility_attracting_cm2Vs"] / r["mobility_repelling_cm2Vs"]
                                                          for r in NL["sign_test_shen_sheet"]) / 10))
        ew = [c for c in NL["elwaradi_300K"].values()]
        out["NlElwMuLinesMillion"] = "%d" % math.floor(min(c["mobility_bare_lines_only_cm2Vs"] for c in ew) / 1e6)
    if os.path.exists(os.path.join(R, "dft_e15.json")):                 # shear piezoelectric constant
        E15 = J("dft_e15.json")
        for m in ("GaN", "AlN"):
            out["EfifteenDFT" + m] = f(E15[m]["e15_proper_Cm2"], 2)
            out["CffDFT" + m] = "%d" % round(E15[m]["C44_GPa"])
            out["DfifteenDFT" + m] = f(E15[m]["d15_pm_per_V"], 1)
    if os.path.exists(os.path.join(R, "line_strain.json")):             # strain field of each dislocation
        ST = J("line_strain.json")
        cs = [c for c in ST["shen_77K"] if c["label"] != "no strain field" and not c["label"].startswith("check")]
        base = [c for c in ST["shen_77K"] if c["label"] == "baseline"][0]
        ests = [e for c in cs for e in c["Lambda_estimate_e_per_nm"]]
        out["StrEstLo"], out["StrEstHi"] = f(min(ests), 2), f(max(ests), 2)
        out["StrBaseEstLo"] = f(min(base["Lambda_estimate_e_per_nm"]), 2)
        out["StrBaseEstHi"] = f(max(base["Lambda_estimate_e_per_nm"]), 2)
        out["StrStrictLo"] = f(min(c["Lambda_strict_e_per_nm"] for c in cs), 2)
        out["StrStrictHi"] = f(max(c["Lambda_strict_e_per_nm"] for c in cs), 2)
        so = [c["mobility_strain_only_cm2Vs"] for c in cs]
        out["StrOnlyLoK"] = "%d" % (math.floor(min(so) / 1000))
        out["StrOnlyHiK"] = "%d" % (10 * round(max(so) / 10000))
        out["StrOnlyBaseK"] = "%d" % round(base["mobility_strain_only_cm2Vs"] / 1000)
        cc = [c["core_charge_e_per_nm"] for c in cs]
        out["StrCoreLo"], out["StrCoreHi"] = f(min(cc), 2), f(max(cc), 2)
        mb = [x for c in cs for x in c["mobility_bare_with_reference_cm2Vs"]]
        out["StrMuBareLo"] = "%d" % (10 * round(min(mb) / 10))
        out["StrMuBareHi"] = "%d" % (10 * round(max(mb) / 10))
        out["StrFracLo"] = f(min(ests) / LX["shen_77K"]["Lambda_bare_e_per_nm"], 2)
        out["StrFracHi"] = f(max(ests) / LX["shen_77K"]["Lambda_bare_e_per_nm"], 2)
        out["StrCheckFT"] = "%.0e" % ST["check_strain_fourier_transforms"]
        out["StrCheckParts"] = "%.0e" % ST["check_integration_by_parts"]
        att = [c for c in ST["compressed_sign_test"] if "attract" in c["label"]][0]["rows"]
        rep = [c for c in ST["compressed_sign_test"] if "repel" in c["label"]][0]["rows"]
        out["CompNeutral"] = "%d" % (10 * round(att[0]["mobility_lines_cm2Vs"] / 10))
        r064 = [r for r in att if abs(r["Lambda_abs_e_per_nm"] - 0.64) < 1e-9][0]
        out["CompAttrHundredK"] = "%d" % math.floor(r064["mobility_lines_cm2Vs"] / 1e5)
        r084 = [r for r in rep if abs(r["Lambda_abs_e_per_nm"] - 0.84) < 1e-9][0]
        out["CompRep"] = "%d" % (10 * round(r084["mobility_lines_cm2Vs"] / 10))
    if os.path.exists(os.path.join(R, "dft_defpot.json")):              # conduction-band deformation potentials
        DPJ = J("dft_defpot.json")
        z = DPJ["a_cz"]
        out["DefGapZ"] = f(z["+0.020"]["gap_change"] / 0.02, 1)          # stretched along c
        out["DefFieldJump"] = "%.3f" % abs(z["+0.020"]["superlattice"]["field_A_eV_per_A"]
                                           - z["+0.020"]["superlattice"]["field_B_eV_per_A"])
        out["DefXxFit"] = "%.3f" % max(DPJ["a_ct"]["+0.020"]["superlattice"]["fit_residual_eV"])
        sx = DPJ["a_ct"]["+0.020"]["superlattice"]
        if "a_ct_check_n3" in DPJ:
            out["DefActCheck"] = f(DPJ["a_ct_check_n3"]["a_c_eV"], 1)
        if "a_cz_check_n4" in DPJ:
            out["DefAczCheck"] = f(DPJ["a_cz_check_n4"]["a_c_eV"], 1)
        out["DefActAvg"] = f(abs(sx["offset_from_layer_centres_eV"] - sx["dV_strained_minus_ref_eV"]) / 0.02, 2)
    if os.path.exists(os.path.join(R, "dft_defpot_best.json")):         # convergence of the deformation potentials
        BE = J("dft_defpot_best.json")
        pa = BE["a_ct_parts"]
        out["DefActLo"] = f(max(BE["a_ct_range"]), 1)
        out["DefActHi"] = f(min(BE["a_ct_range"]), 1)
        out["DefActTwo"] = f(pa["one sign, two-cell layers, production"], 1)
        out["DefActFour"] = f(pa["one sign, four-cell layers, 30 Ry, k (1,2,3)"], 1)
        out["DefActSecond"] = f(pa["second-order part removed by both signs"], 1)
        out["DefActThick"] = f(pa["thickness, two to four cells"], 1)
        out["DefActKmesh"] = f(pa["k mesh (1,2,3) to (2,3,4)"], 2)
        out["DefActCut"] = f(abs(pa["cutoff 40 to 30 Ry, two-cell layers"]), 2)
        ck = list(BE["a_cz_checks"].values()) + [BE["a_cz"]]
        out["DefAczConv"] = f(max(ck) - min(ck), 2)
    if os.path.exists(os.path.join(R, "line_aniso.json")):              # hexagonal elasticity, kinds of line
        AN = J("line_aniso.json")
        LB = AN["bare_end_e_per_nm_edge_a"]
        by = {c["label"]: c for c in AN["shen_77K"]}
        # quoted ranges: rows marked "check" (earlier or rough deformation potentials, or none) are tests,
        # and one sign of the c parts gives the same result as random signs (mirror-image lines)
        cs = [c for c in AN["shen_77K"] if not c["label"].startswith("check") and "one sign" not in c["label"]]
        nd = by["check: a + c, no deformation potential"]
        e8 = by["check: a + c, -8 eV for both"]
        out["ApcEightFracLo"] = f(min(e8["fraction_estimate"]), 2)
        out["ApcEightFracHi"] = f(max(e8["fraction_estimate"]), 2)
        out["ApcOnlyHund"] = "%d" % (100 * round(by["a + c, c parts of random sign"]["mobility_strain_only_cm2Vs"] / 100))
        apo = [c["mobility_strain_only_cm2Vs"] for c in cs if c["kind"] == "a+c random"
               and not c.get("core_spread_nm", 0.0)]                         # point-like cores
        out["ApcCoreThreeOnly"] = "%d" % (100 * round(by["a + c, core spread over 0.3 nm"]["mobility_strain_only_cm2Vs"] / 100))
        out["ApcCoreOneOnlyK"] = "%d" % round(by["a + c, core spread over 1 nm"]["mobility_strain_only_cm2Vs"] / 1000)
        out["EdgeCoreOneOnlyK"] = "%d" % (10 * round(by["a, edge, core spread over 1 nm"]["mobility_strain_only_cm2Vs"] / 10000))
        c2 = by["check: a + c, core spread over 2 nm"]
        out["ApcCoreTwoFracLo"] = f(min(c2["fraction_estimate"]), 2)
        out["ApcCoreTwoFracHi"] = f(max(c2["fraction_estimate"]), 2)
        out["ApcCoreTwoStrict"] = f(c2["fraction_strict"], 2)
        pt = [c for c in cs if c["kind"] == "a+c random" and not c.get("core_spread_nm", 0.0)]
        fpt = [e for c in pt for e in c["fraction_estimate"]]
        out["ApcPointFracLo"], out["ApcPointFracHi"] = f(min(fpt), 2), f(max(fpt), 2)
        out["ApcPointStrictHi"] = f(max(c["fraction_strict"] for c in pt), 2)
        out["ApcOnlyLo"] = "%d" % (100 * round(min(apo) / 100))
        out["ApcOnlyHi"] = "%d" % (100 * round(max(apo) / 100))
        DD = AN["deformation_potentials_eV"]
        out["DefAcz"] = f(DD["dft_a_cz"], 1)
        out["DefAczLo"] = f(max(DD["dft_a_cz_range"]), 1)
        out["DefAczHi"] = f(min(DD["dft_a_cz_range"]), 1)
        out["DefAct"] = f(DD["dft_a_ct"], 1)
        out["DefAczGap"] = f(DD["gap_corrected_a_cz"], 1)
        out["DefActGap"] = f(DD["gap_corrected_a_ct"], 1)
        out["ApcNoDefFracLo"] = f(min(nd["fraction_estimate"]), 2)
        out["ApcNoDefFracHi"] = f(max(nd["fraction_estimate"]), 2)
        out["ApcNoDefOnly"] = "%d" % (10 * round(nd["mobility_strain_only_cm2Vs"] / 10))
        fr = [e for c in cs for e in c["fraction_estimate"]]
        out["AniFracLo"], out["AniFracHi"] = f(min(fr), 2), f(max(fr), 2)
        out["AniEstLo"], out["AniEstHi"] = f(min(fr) * LB, 2), f(max(fr) * LB, 2)
        out["AniStrictHi"] = f(max(c["fraction_strict"] for c in cs) * LB, 2)
        out["AniStrictFracHi"] = f(max(c["fraction_strict"] for c in cs), 2)
        apc = [c for c in cs if c["kind"] == "a+c random"]
        fa = [e for c in apc for e in c["fraction_estimate"]]
        out["ApcFracLo"], out["ApcFracHi"] = f(min(fa), 2), f(max(fa), 2)
        out["ApcEstLo"], out["ApcEstHi"] = f(min(fa) * LB, 2), f(max(fa) * LB, 2)
        out["ApcStrictFracHi"] = f(max(c["fraction_strict"] for c in apc), 2)
        out["ApcStrictHi"] = f(max(c["fraction_strict"] for c in apc) * LB, 2)
        ed = by["a, edge (anisotropic)"]
        out["AniEdgeEstLo"] = f(min(ed["fraction_estimate"]) * LB, 2)
        out["AniEdgeEstHi"] = f(max(ed["fraction_estimate"]) * LB, 2)
        out["AniEdgeFracLo"] = f(min(ed["fraction_estimate"]), 2)
        out["AniEdgeFracHi"] = f(max(ed["fraction_estimate"]), 2)
        out["AniEdgeOnlyK"] = "%d" % round(ed["mobility_strain_only_cm2Vs"] / 1000)
        for key, lab in (("Split", "a + c, split 2.4 nm with stacking fault"), ("Sixty", "60 degree basal"),
                         ("Thirty", "30 degree basal")):
            c = by[lab]
            out[key + "FracLo"] = f(min(c["fraction_estimate"]), 2)
            out[key + "FracHi"] = f(max(c["fraction_estimate"]), 2)
        mb = [x for c in cs for x in c["mobility_bare_with_reference_cm2Vs"]]
        out["AniMuBareLo"] = "%d" % (10 * round(min(mb) / 10))
        out["AniMuBareHi"] = "%d" % (10 * round(max(mb) / 10))
        # bare ends with no other scattering at all: the lines alone (every case saturates)
        ml = [c["rows"][-1]["mobility_lines_cm2Vs"] for c in cs]
        out["LinesBareLo"] = "%d" % (10 * round(min(ml) / 10))
        out["LinesBareHi"] = "%d" % (10 * round(max(ml) / 10))
        out["StrainedMuLo"] = "%d" % (10 * round(min(AN["mu_ref_cm2Vs"]) / 10))
        out["StrainedMuHi"] = "%d" % (10 * round(max(AN["mu_ref_cm2Vs"]) / 10))
        sp = json.load(open(os.path.join(R, "..", "data", "shen2000_fig3_digitized.json")))
        idx = [i for i, t in enumerate(sp["spacer_nm"]) if 10 <= t <= 30]          # strained, donors farther away
        out["SpacerMuLo"] = "%d" % (10 * round(min(sp["mu_77K_cm2Vs"][i] for i in idx) / 10))
        out["SpacerMuHi"] = "%d" % (10 * round(max(sp["mu_77K_cm2Vs"][i] for i in idx) / 10))
        out["SpacerNLo"] = f(min(sp["ns_77K_1e13cm2"][i] for i in idx), 2)
        out["SpacerNHi"] = f(max(sp["ns_77K_1e13cm2"][i] for i in idx), 2)
        th = json.load(open(os.path.join(R, "..", "data", "shen2000_fig2_digitized.json")))
        out["MuSeventyFive"] = "%d" % th["mu_77K_cm2Vs"][th["thickness_nm"].index(75)]
        if os.path.exists(os.path.join(R, "mobility_floor.json")):          # scattering the sample cannot avoid
            MF = J("mobility_floor.json")
            rl = MF["samples"]["100"]
            out["FloorMuK"] = "%d" % round(rl["floor_cm2Vs"] / 1000)
            out["FloorBareHi"] = "%d" % (10 * round(MF["bare_lines_with_floor_cm2Vs"]["floor"][1] / 10))
            out["CleanLo"] = "%d" % round(MF["factor_cleaner_needed"][0])
            out["CleanHi"] = "%d" % round(MF["factor_cleaner_needed"][1])
            out["RoughDropMax"] = f(MF["roughness_drop_factor_max"], 1)
            bb = MF["bare_ends_best_case_cm2Vs"][1]
            out["BareBestMu"] = "%d" % (10 * round(bb / 10))
            out["BareBestBelow"] = "%d" % round(100 * (1 - bb / rl["mu_measured_cm2Vs"]))
        if os.path.exists(os.path.join(R, "hall_check.json")):              # are Hall densities true densities?
            HC = J("hall_check.json")
            out["HallFacLo"], out["HallFacHi"] = f(HC["hall_factor_range"][0], 3), f(
                max(v["with_other_scattering"] for k, v in HC["anisotropy"].items() if k != "one family"), 3)
            out["HallThermal"] = f(HC["thermal_factor_relaxed"] - 1, 3)
            sb = HC["subbands"]
            out["SubRel"] = "%d" % round(100 * sb["100"]["second_subband_share"])
            st = [v["second_subband_share"] for k, v in sb.items() if float(k) <= 65]
            out["SubStrLo"], out["SubStrHi"] = "%d" % round(100 * min(st)), "%d" % round(100 * max(st))
            out["SubBiasMax"] = "%d" % round(100 * (1 - min(v["hall_over_true_mu2_over_mu1_0.3"] for v in sb.values())))
            out["HallShiftLo"] = f(HC["fraction_shift_range"][0], 2)
            out["HallShiftHi"] = f(HC["fraction_shift_range"][1], 2)
        out["AniCoreEdge"] = f(AN["core_charge_e_per_nm"]["a_edge_anisotropic"], 2)
        ck = AN["checks"]
        def sci(x):
            e = int(math.floor(math.log10(x)))
            mnt = round(x / 10 ** e)
            if mnt == 10:
                mnt, e = 1, e + 1
            return "10^{%d}" % e if mnt == 1 else r"%d\times10^{%d}" % (mnt, e)
        out["AniCheckIso"] = sci(ck["isotropic_limit_vs_Hirth_Lothe"])
        out["AniCheckFT"] = sci(ck["fourier_transform_vs_fft"])
        out["AniCheckK"] = "%.0e" % max(ck["glide_plane_stress_vs_closed_form"], 1e-15)
        out["AniCheckScrew"] = "%.0e" % ck["pure_screw_potential_relative_to_edge"]
        out["AniCheckNearIso"] = "%.0e" % ck["near_isotropic_vs_run_line_strain"]
        out["AniKa"] = "%d" % round(ck["energy_factor_GPa"]["b_in_plane"])
        out["AniKc"] = "%d" % round(ck["energy_factor_GPa"]["b_along_c"])
        att = [c for c in AN["compressed_sign_test"] if c["kind"] == "a+c random" and "attract" in c["label"]][0]["rows"]
        rep = [c for c in AN["compressed_sign_test"] if c["kind"] == "a+c random" and "repel" in c["label"]][0]["rows"]
        atE = [c for c in AN["compressed_sign_test"] if c["kind"] == "a" and "attract" in c["label"]][0]["rows"]
        reE = [c for c in AN["compressed_sign_test"] if c["kind"] == "a" and "repel" in c["label"]][0]["rows"]
        pick = lambda rows, fr_: [r for r in rows if abs(r["fraction_of_bare"] - fr_) < 1e-9][0]["mobility_lines_cm2Vs"]  # noqa: E731
        out["CompApcNeutral"] = "%d" % (10 * round(att[0]["mobility_lines_cm2Vs"] / 10))
        cc = {c["label"]: c["rows"] for c in AN["compressed_sign_test"]}
        if "compressed, a+c random, lines attract, core 1 nm" in cc:
            ac, rc = cc["compressed, a+c random, lines attract, core 1 nm"], cc["compressed, a+c random, lines repel, core 1 nm"]
            out["CompApcCoreNeutral"] = "%d" % (10 * round(ac[0]["mobility_lines_cm2Vs"] / 10))
            out["CompApcCoreAttr"] = "%d" % (100 * round(pick(ac, 0.24) / 100))
            out["CompApcCoreRep"] = "%d" % (10 * round(pick(rc, 0.32) / 10))
        out["CompApcAttr"] = "%d" % (100 * round(pick(att, 0.24) / 100))
        out["CompApcRep"] = "%d" % (10 * round(pick(rep, 0.32) / 10))
        out["CompEdgeNeutral"] = "%d" % (10 * round(atE[0]["mobility_lines_cm2Vs"] / 10))
        out["CompEdgeAttrK"] = "%d" % round(pick(atE, 0.24) / 1000)
        out["CompEdgeAttrM"] = "%d" % math.floor(pick(atE, 0.24) / 1e6)
        out["CompEdgeRep"] = "%d" % (10 * round(pick(reE, 0.32) / 10))
    if os.path.exists(os.path.join(R, "crack_share.json")):             # part of the relaxation from cracks
        CS = J("crack_share.json")
        d = {round(x["phi"], 2): x for x in CS["density"]}
        out["CrackFracTwenty"], out["CrackSigTwenty"] = f(d[0.2]["fraction_of_bare"], 2), f(d[0.2]["sigma"], 2)
        out["CrackBareSigTwenty"] = f(d[0.2]["bare_ends_sigma_away"], 1)
        out["CrackBareSigThirty"] = f(d[0.3]["bare_ends_sigma_away"], 1)
        out["CrackPhiMax"] = f(CS["phi_max_bare_excluded_min"], 2)
    if os.path.exists(os.path.join(R, "gan_strain.json")):              # GaN under the barriers compressed
        GS = J("gan_strain.json")
        out["GanStrainTyp"] = f(-100 * GS["kisielowski_strain"], 2)
        out["GanShenChange"] = "%.0e" % max(GS["max_change_of_fraction_with_shen_definition"], 1e-9)
        alt = [c for c in GS["cases"] if c["definition"] != "Shen definition"][0]
        out["GanOtherDefFrac"] = f(alt["fraction_of_bare"], 2)
    if os.path.exists(os.path.join(R, "depth_profile.json")):           # where the 2DEG feels the relaxation
        DP = J("depth_profile.json")
        out["DepFree"] = "%d" % round(DP["free_electrons_start"]["relaxed, 100 nm, fitted charge"]["free_electrons_from_nm"])
        st = [v["free_electrons_from_nm"] for k, v in DP["free_electrons_start"].items() if k.startswith("relaxed")]
        out["DepFreeLo"], out["DepFreeHi"] = "%d" % math.floor(min(st)), "%d" % math.ceil(max(st))
        out["DepSplit"] = "%d" % (DP["split_height_nm"] + 3)        # above the interface: 3 nm spacer + h
        out["DepUpper"] = f(100 * DP["upper_over_lower_sensitivity"], 1)
        nn = DP["relaxation_needed_near_interface"]["neutral lines"]["n_at_R1_1e13"]
        out["DepNeutralFull"] = f(nn, 2)
        out["DepNeutralExcess"] = "%d" % round(100 * (nn / DP["n_measured_1e13"] - 1))
        out["DepBareR"] = f(DP["relaxation_needed_near_interface"]["bare ends"]["R_needed"], 2)
        fr = {round(x["R_near_interface"], 2): x for x in DP["fits"]}
        for key, k in (("Six", 0.6), ("Nine", 0.9), ("One", 1.0)):
            out["DepFrac" + key], out["DepSig" + key] = f(fr[k]["fraction_of_bare"], 2), f(fr[k]["sigma"], 2)
        out["DepBareSigSix"] = f(fr[0.6]["bare_ends_sigma_away"], 1)
        if "donor_depth_check" in DP:
            dc = DP["donor_depth_check"].values()
            out["DepDonLo"] = "%d" % math.floor(min(v["neutral_donors_from_nm"] for v in dc))
            out["DepDonHi"] = "%d" % math.ceil(max(v["neutral_donors_from_nm"] for v in dc))
            out["DepDonUpper"] = f(100 * max(v["upper_over_lower_sensitivity"] for v in dc), 1)
        if "undoped_85nm" in DP:
            out["DepUndoped"] = "%d" % math.ceil(100 * DP["undoped_85nm"]["largest_difference_over_relaxation_change"])
        if os.path.exists(os.path.join(R, "crack_share.json")):
            out["MobBareR"] = f(DP["R_xray"] * (1 - J("crack_share.json")["phi_max_bare_excluded_min"]), 2)
    if os.path.exists(os.path.join(R, "crack_spacing.json")):           # cracks needed to lower r1
        CS2 = J("crack_spacing.json")["cases"]
        b = CS2["density needs for bare ends"]
        out["CrackSpBareLo"], out["CrackSpBareHi"] = f(b["spacing_one_family_um"], 1), f(b["spacing_three_families_um"], 1)
        m = CS2["mobility limit for bare ends"]
        out["CrackSpMobLo"], out["CrackSpMobHi"] = f(m["spacing_one_family_um"], 1), f(m["spacing_three_families_um"], 1)
        s6 = CS2["r1 = 0.6"]
        out["CrackSpSixLo"], out["CrackSpSixHi"] = f(s6["spacing_one_family_um"], 1), f(s6["spacing_three_families_um"], 1)
    if os.path.exists(os.path.join(R, "core_width.json")):              # Peierls-Nabarro core widths
        CW = J("core_width.json")
        out["CoreZetaLo"], out["CoreZetaHi"] = f(CW["zeta_min_nm"], 2), f(CW["zeta_max_nm"], 2)
        out["CoreNu"] = f(CW["poisson_ratio"], 2)
    if os.path.exists(os.path.join(R, "line_discrete.json")):           # lines made of separate charges
        DC = J("line_discrete.json")
        mus = [r["mobility_random_filling_cm2Vs"] for c in DC["cases"] for r in c["rows"]
               if 0.7 <= r["Lambda_e_per_nm"] <= 1.2]
        out["DiscMuLoK"] = "%d" % math.floor(min(mus) / 1000)
        out["DiscCheck"] = "%.0e" % abs(DC["check_remote_limit"])
        if "estimate_shift_fraction_of_bare_max" in DC:
            out["DiscShift"] = f(DC["estimate_shift_fraction_of_bare_max"], 2)
    if os.path.exists(os.path.join(R, "plan_rejection.json")):          # chance to rule out a line charge
        PR = {(r["design"], r["sigma_R"]): r for r in J("plan_rejection.json")["rows"]}
        pc = lambda d, k, sR=0.05: "%d" % round(100 * PR[(d, sR)][k]["chance"])  # noqa: E731
        out["RejBareShen"] = pc("Shen design", "bare ends")
        out["RejNeutShen"] = pc("Shen design", "neutral")
        out["RejBareFour"] = pc("4 strained + 4 relaxed", "bare ends")
        out["RejNeutFour"] = pc("4 strained + 4 relaxed", "neutral")
        out["RejBareEight"] = pc("8 strained + 8 relaxed", "bare ends")
        out["RejNeutEight"] = pc("8 strained + 8 relaxed", "neutral")
        out["RejBareHalf"] = pc("8 strained + 8 relaxed, half the scatter", "bare ends")
        out["RejNeutHalf"] = pc("8 strained + 8 relaxed, half the scatter", "neutral")
    if os.path.exists(os.path.join(R, "hiroki_analysis.json")):
        Hh = J("hiroki_analysis.json")
        hd = json.load(open(os.path.join(ROOT, "data", "hiroki2002_digitized.json")))
        rt = hd["fig2a_40nm"]
        rr = [a / b for a, b in zip(rt["ns_RT_1e12"][:2], rt["ns_77K_1e12"][:2])]
        out["HRatioLo"], out["HRatioHi"] = f(min(rr), 2), f(max(rr), 2)

        def rng(xs, t, name):
            v = [Hh[tr][xs]["phi"][p]["relaxed"][t]["R_needed"][name] for tr in ("as_measured", "scaled_to_77K")
                 for p in Hh[tr][xs]["phi"]]
            return v
        shen_best = [k for k in Hh["as_measured"]["0.35"]["phi"]["0.5"]["relaxed"]["85"]["R_needed"]
                     if k.startswith("Shen fraction best")][0]
        for xs, t, tag in (("0.35", "85", "Hc"), ("0.25", "90", "Hq"), ("0.45", "30", "Hf")):
            for name, nm in (("neutral", "Neutral"), ("bulk-terminated", "Bulk"), (shen_best, "Shen")):
                v = rng(xs, t, name)
                ok = [x for x in v if x is not None]
                out[tag + nm + "Lo"] = f(min(ok), 2) if ok else "none"
                out[tag + nm + "Hi"] = f(max(ok), 2) if ok else "none"
                out[tag + nm + "None"] = "%d" % (len(v) - len(ok))
            out[tag + "Cases"] = "%d" % len(rng(xs, t, "neutral"))
        m = hd["fig4b_map_85nm_x0.35"]["R_of_contour_pixels"]
        out["HmapRmax"], out["HmapRmed"], out["HmapRmin"] = f(m["max"], 2), f(m["median"], 2), f(-m["min"], 2)
        out["HShenF"] = f(Hh["shen_fraction"]["best"], 2)
    if os.path.exists(os.path.join(R, "hiroki_map.json")):
        Mp = J("hiroki_map.json")
        v = [c["0.2"] for c in Mp["cases"].values() if c["0.2"] is not None]
        out["HfracLo"], out["HfracHi"] = f(min(v), 2), f(max(v), 2)
        v1 = [c["0.1"] for c in Mp["cases"].values() if c["0.1"] is not None]
        out["HfracOneLo"] = f(min(v1), 2)
    if os.path.exists(os.path.join(R, "kp_check.json")):
        K = J("kp_check.json")
        ref = [s[0] for s in K["subbands_ref"]]
        dev = [abs(a / b - 1) for a, b in zip(K["occupations_cm2"][:4], ref)]
        out["KpOccDev"] = f(100 * max(dev), 1)
        out["KpCentroid"] = f(K["centroid_nm"]["kpenvelope"], 2)
        out["KpCentroidRef"] = f(K["centroid_nm"]["gan2dhg (PRB archive)"], 2)
        out["KpRateDev"] = f(100 * abs(K["line_rate_ratio_kp_over_ref_same_subbands"] - 1), 1)
    if os.path.exists(os.path.join(R, "prediction.json")):
        P = J("prediction.json")
        for case, pre in (("Al0.30Ga0.70N on GaN strained to AlN", "Slope"), ("GaN on AlN", "SlopeGA")):
            g = P["cases"][case]
            for k, nm in (("bare ends", "Bare"), ("Shen fraction", "Bound"), ("neutral", "Neutral"),
                          ("trapped (Shen)", "Trap")):
                v = sorted(g[c][k]["slope_cm2_per_unit_R"] / 1e13 for c in ("PBEsol", "HSE"))
                out[pre + nm + "Lo"], out[pre + nm + "Hi"] = f(v[0], 1), f(v[1], 1)
            v = sorted(g[c]["diff_R0.2_C_m2"]["bound minus trapped"] for c in ("PBEsol", "HSE"))
            out[pre.replace("Slope", "DiffBT") + "Lo"], out[pre.replace("Slope", "DiffBT") + "Hi"] = f(v[0], 3), f(v[1], 3)
            v = sorted(abs(g[c]["eps_c"]) * 100 for c in ("PBEsol", "HSE"))
            out[pre.replace("Slope", "Mis")] = f(v[0], 1)
            if pre == "Slope":
                c = g["PBEsol"]
                out["SlopePerLam"] = f((c["Shen fraction"]["slope_cm2_per_unit_R"] - c["neutral"]["slope_cm2_per_unit_R"])
                                       / c["Shen fraction"]["Lambda_e_per_nm"] / 1e13, 2)
        a3 = P["cases"]["Al0.30Ga0.70N on GaN"]
        out["YeBareHSE"] = f(-a3["HSE"]["relaxed_C_m2"]["bare ends"], 3)
        v = sorted(a3[c]["Shen fraction"]["relaxed_cm2"] / 1e13 for c in ("PBEsol", "HSE"))
        out["AlThirtyShenLo"], out["AlThirtyShenHi"] = f(v[0], 1), f(v[1], 1)
        v = sorted(a3[c]["neutral"]["relaxed_cm2"] / 1e13 for c in ("PBEsol", "HSE"))
        out["AlThirtyNeutralLo"], out["AlThirtyNeutralHi"] = f(v[0], 1), f(v[1], 1)
        out["FzeroHSE"] = f(a3["HSE"]["f_zero_relaxed"], 2)
        out["FzeroPBE"] = f(a3["PBEsol"]["f_zero_relaxed"], 2)
        eo = P["odd_even_Al0.30"]
        v = sorted(abs(eo[c]["sum_trapped_C_m2"]) for c in ("PBEsol", "HSE"))
        out["SumTrapLo"], out["SumTrapHi"] = f(v[0], 2), f(v[1], 2)
        out["EvenBoundMax"] = "%.0e" % max(abs(eo[c][k]["even_C_m2"]) for c in ("PBEsol", "HSE")
                                          for k in ("bare ends", "neutral", "Shen fraction", "electron counting"))
        out["DqHalf"] = f(eo["PBEsol"]["dq_e_per_nm_for_dsig_1e-3"]["0.5"], 2)
        out["DqQuarter"] = f(eo["PBEsol"]["dq_e_per_nm_for_dsig_1e-3"]["0.25"], 2)
        out["DlamHalf"] = f(eo["PBEsol"]["dLambda_e_per_nm_for_dsig_1e-3"]["0.5"], 2)
        out["DlamQuarter"] = f(eo["PBEsol"]["dLambda_e_per_nm_for_dsig_1e-3"]["0.25"], 2)
        out["MisStretch"] = f(abs(P["cases"]["Al0.30Ga0.70N on GaN"]["PBEsol"]["eps_c"]) * 100, 2)
        out["FracHSE"] = f(P["f"]["HSE"], 2)
        out["FracPBE"] = f(P["f"]["PBEsol"], 2)
    if os.path.exists(os.path.join(R, "shen_uncertainty_hse.json")):
        bh = J("shen_uncertainty_hse.json")["phi"]["0.5"]["fit_B"]
        out["FracLPHSE"] = f(bh["fraction_of_bulk"], 2)
        out["FracLPHSEsig"] = f(bh["fraction_sigma"], 2)
    if os.path.exists(os.path.join(R, "shen_uncertainty.json")):
        b = J("shen_uncertainty.json")["phi"]["0.5"]["fit_B"]
        out["LamOneSigLo"] = f(abs(b["values"]["Lambda_e_per_nm"]) - b["sigma"]["Lambda_e_per_nm"], 1)
        out["LamOneSigHi"] = f(abs(b["values"]["Lambda_e_per_nm"]) + b["sigma"]["Lambda_e_per_nm"], 1)
        b0 = J("shen_analysis.json")["baseline"]["77K_mu2_0"]
        out["LineSpacing"] = "%d" % (10 * round(b0["line_spacing_nm_hexagonal"] / 10))
        out["StripWidth"] = "%d" % round(abs(b["values"]["Lambda_e_per_nm"]) / (b0["mobility"]["n2DEG_relaxed"] * 1e-14))
        out["StripWidthBare"] = "%d" % round(abs(b0["predictions_t100"]["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
                                            / (b0["mobility"]["n2DEG_relaxed"] * 1e-14))
    if os.path.exists(os.path.join(R, "elwaradi_analysis.json")):
        E = J("elwaradi_analysis.json")
        bare, others, lfit, rms = [], {}, [], []
        for key, row in E["cases"].items():
            rms.append(row["rms_all_four_after_mean_cal"])
            for rk, rr in row["t20"].items():
                for cal, pred in rr["pred"].items():
                    if cal == "none":
                        continue
                    bare.append(pred["bare ends"])
                    for h, v in pred.items():
                        others.setdefault(h, []).append(v)
                for cal, L in rr["Lambda_fit_e_per_nm"].items():
                    if cal != "none" and L is not None:
                        lfit.append(L)
        out["ElwBareLo"], out["ElwBareHi"] = f(min(bare) / 1e12, 1), f(max(bare) / 1e12, 1)
        out["ElwBareBelow"] = "%d" % sum(1 for b in bare if b < 2.2e12)
        for h, nm in (("neutral", "Neutral"), ("bound (Shen fraction)", "Bound"), ("trapped (Shen magnitude)", "Trap")):
            out["Elw" + nm + "Lo"], out["Elw" + nm + "Hi"] = f(min(others[h]) / 1e12, 1), f(max(others[h]) / 1e12, 1)
        out["ElwLamLo"], out["ElwLamHi"] = f(min(lfit), 1), f(max(lfit), 1)
        out["ElwRmsLo"], out["ElwRmsHi"] = "%d" % round(100 * min(rms)), "%d" % round(100 * max(rms))
        out["ElwNcases"] = "%d" % len(bare)
        if "mobility_t20" in E:
            mb = E["mobility_t20"]
            out["ElwMobStrictLo"] = f(min(v["Lambda_strict_upper_bound_e_per_nm"] for v in mb.values()), 1)
            out["ElwMobStrictHi"] = f(max(v["Lambda_strict_upper_bound_e_per_nm"] for v in mb.values()), 1)
            out["ElwLamBare"] = f(abs(list(mb.values())[0]["Lambda_bare_e_per_nm"]), 2)
            out["ElwMobEstLo"] = f(min(v["Lambda_estimate_vs_50nm_e_per_nm"] for v in mb.values()), 1)
            out["ElwMobEstHi"] = f(max(v["Lambda_estimate_vs_50nm_e_per_nm"] for v in mb.values()), 1)
            out["ElwScat"] = "%.1f" % (abs(list(mb.values())[0]["Lambda_bare_e_per_nm"])
                                       / max(v["Lambda_strict_upper_bound_e_per_nm"] for v in mb.values())) ** 2
    if os.path.exists(os.path.join(R, "jiang_analysis.json")):
        Jg = J("jiang_analysis.json")
        rat = [x for p in Jg["phi"].values() for x in p["measured_over_model"][2:]]
        out["JiangRatioLo"], out["JiangRatioHi"] = f(min(rat), 2), f(max(rat), 2)
        for k, nm in (("bulk-terminated (H, improper)", "Bare"), ("Shen fraction", "Shen"),
                      ("neutral lines", "Neutral")):
            v = [p["R_for_10pct_drop_100nm"][k] for p in Jg["phi"].values()]
            out["JiangR" + nm + "Lo"], out["JiangR" + nm + "Hi"] = f(min(v), 2), f(max(v), 2)
        c = {r["t_nm"]: r for r in Jg["comparison"]}
        out["JiangHundred"] = f(c[100]["jiang_SdH_1.4K"] / 1e13, 2)
        out["ShenHundred"] = f(c[100]["shen_Hall_77K"] / 1e13, 2)
    # straight three-direction misfit network (scripts/run_line_network_check.py)
    if os.path.exists(os.path.join(R, "line_network_check.json")):
        Nw = J("line_network_check.json")
        rat = [c["tau_network_over_kernel_N2400"] for c in Nw["cases"]]
        out["NetTauLo"], out["NetTauHi"] = f(min(rat), 1), f(max(rat), 1)
        out["NetDirCheck"] = "%d" % round(100 * max(abs(c["tau_24_directions_over_kernel"] - 1) for c in Nw["cases"]))
        sh = Nw["shen"]
        out["LamMobNet"] = f(sh["77K_mu2_0"]["strict_network"], 1)
        sn = [v["strict_network"] for k, v in sh.items() if k.startswith("77K")]
        out["LamMobNetLo"], out["LamMobNetHi"] = f(min(sn), 1), f(max(sn), 1)
        e77 = [x for k, v in sh.items() if k.startswith("77K") for x in v["estimate_network_with_background"]]
        out["LamMobNetEstLo"], out["LamMobNetEstHi"] = f(min(e77), 1), f(max(e77), 1)
        fac = [v["strict_network"] / v["strict_kernel"] for v in sh.values()]
        el = Nw["elwaradi"]
        fac += [v["strict_network"] / v["strict_kernel"] for v in el.values()]
        out["NetFacLo"], out["NetFacHi"] = f(min(fac), 1), f(max(fac), 1)
        out["ElwMobNetLo"] = f(min(v["strict_network"] for v in el.values()), 1)
        out["ElwMobNetHi"] = f(max(v["strict_network"] for v in el.values()), 1)
        out["ElwMobNetEstLo"] = f(min(v["estimate_network_with_background"] for v in el.values()), 1)
        out["ElwMobNetEstHi"] = f(max(v["estimate_network_with_background"] for v in el.values()), 1)
        if "mixed" in Nw:
            mx = Nw["mixed"]
            out["NetRandDirCheck"] = f(100 * max(abs(c["tau_120_directions_over_kernel"] - 1)
                                                 for c in mx["check_random_limit"]), 1)
            i10 = mx["shen"]["77K_mu2_0"]["f_rand"].index(0.1)
            t = [v["strict"][i10] for v in mx["shen"].values()]
            out["NetTenShenLo"], out["NetTenShenHi"] = f(min(t), 1), f(max(t), 1)
            t = [v["strict"][i10] for v in mx["elwaradi"].values()]
            out["NetTenElwLo"], out["NetTenElwHi"] = f(min(t), 1), f(max(t), 1)
            sf = mx["shen"]["77K_mu2_0"]["straight_fraction_for_bare_strict"]
            out["NetStraightShen"] = "%d" % math.floor(100 * sf)
            sf = [v["straight_fraction_for_bare_strict"] for v in mx["elwaradi"].values()]
            out["NetStraightElw"] = "%d" % math.floor(100 * min(x for x in sf if x is not None))
            assert mx["shen"]["77K_mu2_83"]["straight_fraction_for_bare_strict"] is None
            assert sum(x is None for x in sf) == 1
    if os.path.exists(os.path.join(R, "shen_donor_check.json")):
        Dn = J("shen_donor_check.json")["cases"]
        rows = [v for c in Dn.values() for k, v in c.items() if k.startswith("Ed_")]
        lam = [abs(r["Lambda_fit_e_per_nm"]) for r in rows]
        out["DonorLamLo"], out["DonorLamHi"] = f(min(lam), 2), f(max(lam), 2)
        nb = [r["n_barrier_model_t100"] / 1e12 for r in rows]
        out["DonorNbarLo"], out["DonorNbarHi"] = f(min(nb), 1), f(max(nb), 1)
        out["NbarFull"] = f(J("shen_analysis.json")["baseline"]["77K_mu2_0"]["coherent_t100"]["n_barrier_model"] / 1e12, 1)
    if os.path.exists(os.path.join(R, "shen_t75_check.json")):
        T7 = J("shen_t75_check.json")["cases"]
        v = [c["lambda_min"]["R0.78_as_read"] for c in T7]
        out["TsfMinLo"], out["TsfMinHi"] = f(min(v), 1), f(max(v), 1)
        v = [c["lambda_min"]["R0.78_plus_rms"] for c in T7]
        out["TsfScatLo"], out["TsfScatHi"] = f(min(v), 1), f(max(v), 1)
        out["TsfScatZero"] = "%d" % sum(x == 0.0 for x in v)
        out["TsfCases"] = "%d" % len(v)
    if os.path.exists(os.path.join(R, "shen_rsigma_check.json")):
        Rs = J("shen_rsigma_check.json")
        P0, H0 = Rs["PBEsol"]["rows"], Rs["HSE"]["rows"]
        assert abs(P0["0.05"]["Lambda_sigma"] - Rs["PBEsol"]["stored_fit_B"]["Lambda_e_per_nm"]) < 1e-6
        out["RsigZeroLam"] = f(P0["0.00"]["Lambda_sigma"], 2)
        out["RsigTenLam"] = f(P0["0.10"]["Lambda_sigma"], 2)
        out["RsigTenFrac"] = f(P0["0.10"]["fraction_sigma"], 2)
        out["RsigTenFracHSE"] = f(H0["0.10"]["fraction_sigma"], 2)
        bare = abs(J("shen_analysis.json")["baseline"]["77K_mu2_0"]["predictions_t100"]
                   ["bulk-terminated (H, improper)"]["Lambda_e_per_nm"])
        lam, sg = abs(P0["0.10"]["Lambda_e_per_nm"]), P0["0.10"]["Lambda_sigma"]
        out["RsigTenBulkSig"] = f((bare - lam) / sg, 1)
        out["RsigTenNeutralSig"] = f(lam / sg, 1)
        out["RsigTenPct"] = "%d" % round(100 * sg / lam, -1)
    if os.path.exists(os.path.join(R, "dft_slab_thick.json")):
        T = J("dft_slab_thick.json")["AlN"]
        six = J("dft_slab.json")["AlN"]["sigma_from_field_Cm2"][-1]
        e8 = T["runs"]["8"]
        out["SlabEightAlN"] = f(e8["sigma_Cm2"], 3)
        out["SlabEightDiff"] = "%.4f" % abs(e8["sigma_Cm2"] - six)
        out["SlabEightGap"] = f(e8["gap_eV"], 1)
        if "4" in T["runs"]:
            assert abs(T["runs"]["4"]["sigma_Cm2"] - J("dft_slab.json")["AlN"]["sigma_from_field_Cm2"][0]) < 1e-4
    if os.path.exists(os.path.join(R, "elastic_check.json")):
        E = J("elastic_check.json")["cases"]
        out["ElasticdLam"] = f(max(c["dLambda_e_per_nm_for_10pct"] for c in E.values()), 2)
        out["ElasticdLamLo"] = f(min(c["dLambda_e_per_nm_for_10pct"] for c in E.values()), 2)
        out["ElasticdFracHi"] = f(max(c["d_fraction_for_10pct"] for c in E.values()), 2)
    if os.path.exists(os.path.join(R, "r_alloy_check.json")):
        A = J("r_alloy_check.json")
        out["RxErr"] = f(A["max_shift_of_R_for_dx_0.01"], 2)
        out["RxLo"] = f(min(A["R_at_x"].values()), 2)
        out["RxHi"] = f(max(A["R_at_x"].values()), 2)
        out["BareChangePct"] = f(100 * max(abs(r["relative_change_0.22_to_0.30"])
                                          for r in A["bare_end_e_per_nm"].values()), 1)
        out["RsigFivePct"] = "%d" % round(100 * P0["0.05"]["Lambda_sigma"] / lam, -1)
    if os.path.exists(os.path.join(R, "kp_shen_crosscheck.json")):
        K = J("kp_shen_crosscheck.json")
        dl = max(abs(K[c]["Lambda_fit_e_per_nm"] - K["this_repository"][c]["Lambda_fit_e_per_nm"])
                 for c in ("PBEsol", "HSE"))
        assert dl < 1e-3
        mine = K["this_repository"]["PBEsol"]["predictions_t100_cm2"]
        kpv = K["PBEsol"]["predictions_t100_cm2"]
        pairs = (("bare", "bulk-terminated (H, improper)"), ("electron-counting", "electron counting"),
                 ("neutral", "neutral lines"))
        dn = max(abs(kpv[a] / mine[b] - 1) for a, b in pairs)
        assert dn < 1e-4
        ov = K["code_overlap"]
        assert all(v["shared"] / v["lines"] < 0.05 for v in ov.values())   # "fewer than one in twenty"
        out["KpVersion"] = K["kpenvelope_version"]
        out["KpLamPBE"], out["KpLamHSE"] = f(K["PBEsol"]["Lambda_fit_e_per_nm"], 2), f(K["HSE"]["Lambda_fit_e_per_nm"], 2)
    if os.path.exists(os.path.join(R, "plan_series.json")):
        Pl = J("plan_series.json")
        D = {d["design"]: d for d in Pl["designs"]}
        chk = D["Shen design (check)"]["sigma_Lambda_sR_0.05"]
        assert abs(chk - Pl["fit_B_sigma_Lambda"]) < 1e-3
        out["PlanCheck"] = f(chk, 2)
        out["PlanFourFour"] = f(D["4 strained + 4 relaxed (R = 0.2 to 0.8)"]["sigma_Lambda_sR_0.05"], 2)
        e8 = D["8 strained + 8 relaxed (all twice)"]
        out["PlanEightEight"] = f(e8["sigma_Lambda_sR_0.05"], 2)
        out["PlanHalf"] = f(e8["sigma_Lambda_sR_0.02_scatter_x0.50"], 2)
        out["PlanThird"] = f(e8["sigma_Lambda_sR_0.02_scatter_x0.33"], 2)
        mean = J("shen_analysis.json")["baseline"]["77K_mu2_0"]["pseudomorphic_mean_n2DEG_from_data"] / 1e12
        out["PlanScatterPct"] = "%d" % round(100 * Pl["scatter_1e12"] / mean)
    if os.path.exists(os.path.join(R, "hiroki_95nm_check.json")):
        out["HNinetyFive"] = f(J("hiroki_95nm_check.json")["max_abs_change"], 2)
    # second order in the cell area: exact dilution (1 + e)^-2 against its linear form
    def geo(eps_c, r):
        e1, e2 = eps_c, (1 - r) * eps_c
        return abs(((1 + e2) ** -2 - (1 + e1) ** -2) / (-2 * (e2 - e1)) - 1)
    dd = M.dft()
    g0, f22, f1 = M.algan(0.0, 300.0, dd), M.algan(0.22, 300.0, dd), M.algan(1.0, 300.0, dd)
    out["GeoShen"] = f(100 * geo((g0["a"] - f22["a"]) / f22["a"], 0.78), 1)
    out["GeoAlN"] = f(100 * geo((g0["a"] - f1["a"]) / f1["a"], 0.5), 1)
    if os.path.exists(os.path.join(R, "second_order_check.json")):
        so = J("second_order_check.json")
        out["SecondShen"] = f(100 * max(v["ratio_to_bare_end_term"] for v in so[0]["results"].values()), 1)
        out["SecondAlN"] = f(100 * max(v["ratio_to_bare_end_term"] for v in so[1]["results"].values()), 1)
    if os.path.exists(os.path.join(R, "shen_spacer_analysis.json")):
        sp = J("shen_spacer_analysis.json")["cases"]
        c77 = [v for k, v in sp.items() if k.startswith("77K")]
        out["SpacerRms"] = "%d" % round(100 * max(v["prediction_rms_log_misfit"] for v in c77))
        out["SpacerDrop"] = "%d" % round(100 * (1 - c77[0]["samples"][6]["n2DEG_from_data"]
                                               / c77[0]["samples"][0]["n2DEG_from_data"]))
        rb = [v["s50"][cal]["bulk-terminated (H, improper)"]["R_needed"] for v in c77 for cal in v["s50"]]
        rf = [v["s50"][cal]["line charge of the thickness series"]["R_needed"] for v in c77 for cal in v["s50"]]
        mb = [v["s50"][cal]["bulk-terminated (H, improper)"]["mobility_strict_bound_e_per_nm"]
              for v in c77 for cal in v["s50"]]
        loc = J("shen_spacer_local.json")
        rb += [v["bulk-terminated (H, improper)"] for v in loc.values()]
        rn = [v["neutral lines"] for v in loc.values()]
        mb += [sc[2] for v in loc.values() for sc in v["scan"] if abs(sc[0] + 2.645) < 1e-6]
        out["SpacerRBareLo"], out["SpacerRBareHi"] = f(min(rb), 2), f(max(rb), 2)
        out["SpacerRFitLo"], out["SpacerRFitHi"] = f(min(rf), 2), f(max(rf), 2)
        out["SpacerRNeutLo"], out["SpacerRNeutHi"] = f(min(rn), 2), f(max(rn), 2)
        out["SpacerMobBareLo"], out["SpacerMobBareHi"] = f(min(mb), 1), f(max(mb), 1)
    # hole gases at relaxing GaN/AlN (scripts/run_hole_gas.py)
    if os.path.exists(os.path.join(R, "hole_gas.json")):
        hg = J("hole_gas.json")
        P, Hh = hg["cases"]["PBEsol"], hg["cases"]["HSE"]
        out["HgRCao"] = f(hg["r_cao"], 2)
        out["HgCohPBE"], out["HgCohHSE"] = f(-P["coherent_1e13"], 1), f(-Hh["coherent_1e13"], 1)
        for key, tag in (("bare ends", "Bare"), ("Shen fraction", "Bound"), ("neutral", "Neutral"),
                         ("trapped (Shen)", "Trap")):
            out["HgCao%sPBE" % tag] = f(P[key]["at_r_cao_1e13"], 1)
            out["HgCao%sHSE" % tag] = f(Hh[key]["at_r_cao_1e13"], 1)
            out["HgFull%sPBE" % tag] = f(P[key]["at_r1_1e13"], 1)
            out["HgFull%sHSE" % tag] = f(Hh[key]["at_r1_1e13"], 1)
        out["HgZeroBareHSE"] = f(Hh["bare ends"]["r_zero"], 2)
        out["HgFzeroPBE"], out["HgFzeroHSE"] = f(P["f_zero_relaxed"], 2), f(Hh["f_zero_relaxed"], 2)


if __name__ == "__main__":
    main()


PRINT_HIROKI_TABLE = False


def tables():
    """paper/supp_tables.tex: the tables of the Supplemental Material."""
    sh = J("shen_analysis.json")
    L = []
    b0 = sh["baseline"]["77K_mu2_0"]
    b3 = sh["baseline"]["300K_mu2_83"]
    L.append(r"\begin{table}[h]\caption{\label{tab:shen}Series of Shen \textit{et al.}, measured Hall density"
             r" $n_\mathrm{H}$ and mobility $\mu_\mathrm{H}$ (digitized), and the calibrated model"
             r" for strained barriers, 2DEG density $n_1$ and electrons in the undepleted barrier"
             r" $n_2$. Densities in $10^{13}$~cm$^{-2}$, mobilities in cm$^2$V$^{-1}$s$^{-1}$.}")
    L.append(r"\begin{ruledtabular}\begin{tabular}{rcccccccc}")
    L.append(r"$t$ (nm) & \multicolumn{4}{c}{77 K} & \multicolumn{4}{c}{300 K} \\")
    L.append(r" & $n_\mathrm{H}$ & $\mu_\mathrm{H}$ & $n_1$ & $n_2$ & $n_\mathrm{H}$ & $\mu_\mathrm{H}$ & $n_1$ & $n_2$ \\ \hline")
    for s7, s3 in zip(b0["samples"], b3["samples"]):
        L.append("%d & %.3f & %d & %.3f & %.3f & %.3f & %d & %.3f & %.3f \\\\" % (
            s7["t_nm"], s7["nH_measured"] / 1e13, round(s7["muH_measured"]), s7["n2DEG_model"] / 1e13,
            s7["n_barrier_model"] / 1e13, s3["nH_measured"] / 1e13, round(s3["muH_measured"]),
            s3["n2DEG_model"] / 1e13, s3["n_barrier_model"] / 1e13))
    L.append(r"\end{tabular}\end{ruledtabular}\end{table}")
    # baseline
    L.append(r"\begin{table*}[t]\caption{\label{tab:base}Relaxed sample ($t=100$~nm, $r=0.78$),"
             r" calibration, predicted 2DEG density for the three line charges, the measured"
             r" 2DEG density (after removing the parallel channel where $\mu_2>0$), the line charge"
             r" that reproduces it (baseline, and range over $\phi_B=0.5$ to $2$~eV), and the relaxation of the $t=75$~nm sample that each line charge requires."
             r" Densities in $10^{13}$~cm$^{-2}$, $\Lambda$ in e\,nm$^{-1}$, $\delta\sigma$ in $10^{12}$~cm$^{-2}$.}")
    L.append(r"\begin{ruledtabular}\begin{tabular}{lccc}")
    L.append(r" & 77 K, $\mu_2=0$ & 77 K, $\mu_2=83$ & 300 K, $\mu_2=83$ \\ \hline")
    keys = ("77K_mu2_0", "77K_mu2_83", "300K_mu2_83")
    B = [sh["baseline"][k] for k in keys]

    def row(lab, fn):
        L.append(lab + " & " + " & ".join(fn(b) for b in B) + r" \\")
    row(r"$\phi_B$ (eV)", lambda b: "%.1f" % b["phi_B_eV"])
    row(r"$\delta\sigma$", lambda b: "%.2f" % (b["dsig_cm2"] / 1e12))
    row(r"rms misfit, strained samples (\%)", lambda b: "%.1f" % (100 * b["rms_log_misfit_pseudomorphic"]))
    row(r"coherent barrier", lambda b: "%.3f" % (b["coherent_t100"]["n2DEG_model"] / 1e13))
    for nm, lab in (("bulk-terminated (H, improper)", "bare-end lines"),
                    ("electron counting", "electron-counting lines"), ("neutral lines", "neutral lines")):
        row(lab, lambda b, nm=nm: "%.3f" % (b["predictions_t100"][nm]["n2DEG_model"] / 1e13))
    row("measured 2DEG", lambda b: "%.3f" % (b["samples"][-1]["n2DEG_from_data"] / 1e13))
    row(r"$\Lambda$ from density", lambda b: "%.2f" % b["Lambda_fit_e_per_nm"])
    row(r"$\Lambda$ range over $\phi_B$", lambda b: "%.2f to %.2f" % tuple(sorted(b["Lambda_fit_range_over_phi_grid"])))
    for nm, lab in (("bulk-terminated (H, improper)", "bare ends"), ("electron counting", "electron counting"),
                    ("neutral lines", "neutral"), ("fitted line charge", r"fitted $\Lambda$")):
        row(r"$r$ needed at $t=75$~nm, " + lab,
            lambda b, nm=nm: ("%.2f" % b["R_needed_t75"][nm]) if b["R_needed_t75"].get(nm) is not None else "$>1$")
    L.append(r"\end{tabular}\end{ruledtabular}\end{table*}")
    # sensitivity
    L.append(r"\begin{table*}[t]\caption{\label{tab:sens}Sensitivity tests (one change at a time from the"
             r" baseline). $\Lambda$ from the density and the strict mobility bound on $|\Lambda|$ (Born), in e\,nm$^{-1}$;"
             r" spontaneous-polarization bowing, $\epsilon(x)$ from Eq.~(17) of Ref.~\onlinecite{Ambacher2000} and a $0.05$~nm"
             r" grid change it by at most $0.01$.}")
    L.append(r"\begin{ruledtabular}\begin{tabular}{lcccccc}")
    L.append(r" & \multicolumn{2}{c}{77 K, $\mu_2=0$} & \multicolumn{2}{c}{77 K, $\mu_2=83$} & \multicolumn{2}{c}{300 K, $\mu_2=83$} \\")
    L.append(r"test & $\Lambda$ & bound & $\Lambda$ & bound & $\Lambda$ & bound \\ \hline")
    names = {"cbo_0.65": "band-offset fraction 0.65", "cbo_0.75": "band-offset fraction 0.75",
             "R_0.70": "$r=0.70$", "R_0.85": "$r=0.85$",
             "fit_without_65nm": "calibration without $t=65$~nm",
             "no_offset_calibration": r"no calibration ($\delta\sigma=0$)",
             "constants_Dreyer2016_HSE": r"constants of Ref.~\onlinecite{Dreyer2016}"}
    for v, lab in names.items():
        cells = []
        for k in keys:
            s = sh["sensitivity"].get(k + "/" + v)
            if s is None:
                cells += ["", ""]
                continue
            lf = s["Lambda_fit_e_per_nm"]
            cells += ["%.2f" % lf if lf is not None else "none", "%.2f" % s["Lambda_strict_upper_bound_e_per_nm"]]
        L.append(lab + " & " + " & ".join(cells) + r" \\")
    L.append(r"\end{tabular}\end{ruledtabular}\end{table*}")
    # PRB link: kept in results/prb_link.json, no longer printed in the Supplemental
    # Material (its conversion assumes randomly oriented lines; see CHANGELOG 1.4.0)
    if False and os.path.exists(os.path.join(R, "prb_link.json")):
        P = J("prb_link.json")
        key = "misfit + threading lines, mu_q_H = 95.0"
        L.append(r"\begin{table}[h]\caption{\label{tab:prb}GaN/AlN hole gas, relaxation $r$ (percent of the"
                 r" mismatch) that misfit lines of charge $\Lambda$ need to supply the in-plane line scattering"
                 r" of Ref.~\onlinecite{Mahim2026} (fit with threading lines at $\mu_{q,H}=95$~cm$^2$V$^{-1}$s$^{-1}$),"
                 r" line spacing of a hexagonal network, and the resulting change of the bound charge relative"
                 r" to the measured $4.6\times10^{13}$~cm$^{-2}$.}")
        L.append(r"\begin{ruledtabular}\begin{tabular}{lcccc}")
        L.append(r"lines & $|\Lambda|$ (e/nm) & $r$ (\%) & spacing (nm) & $\Delta\sigma/ep_s$ (\%) \\ \hline")
        for nm, c in P["cases"].items():
            ff = c["fits"][key]
            L.append("%s & %.2f & %s & %s & %s \\\\" % (
                nm.replace("Shen et al.", r"Shen \textit{et al.}").replace("bulk-terminated (H, improper)", "bare ends (H recipe)"), abs(c["Lambda_e_per_nm"]),
                "%.2f" % (100 * ff["relaxed_fraction"]) if ff["possible"] else "$>100$",
                "%.0f" % ff["line_spacing_nm"] if ff["possible"] else "",
                "%.1f" % (100 * ff["delta_relative_to_measured_density"]) if ff["possible"] else ""))
        L.append(r"\end{tabular}\end{ruledtabular}\end{table}")
    # Hiroki et al.: the full table (every surface barrier and both treatments of the
    # room-temperature excess) is no longer printed in the Supplemental Material
    # (since 1.6.1); its numbers are in results/hiroki_analysis.json and in Fig. 3(c).
    if PRINT_HIROKI_TABLE and os.path.exists(os.path.join(R, "hiroki_analysis.json")):
        Hh = J("hiroki_analysis.json")
        best = [k for k in Hh["as_measured"]["0.35"]["phi"]["0.5"]["relaxed"]["85"]["R_needed"]
                if k.startswith("Shen fraction best")][0]
        L.append(r"\begin{table*}[t]\caption{\label{tab:hiroki}Series of Hiroki \textit{et al.}, calibration"
                 r" of each composition on its strained samples (fixed sheet $\delta\sigma$ in $10^{12}$~cm$^{-2}$,"
                 r" rms misfit), model density of a strained barrier of the thickness of the relaxed sample, the"
                 r" measured density (both in $10^{12}$~cm$^{-2}$), and the relaxation $r$ that each line charge needs"
                 r" to reproduce the measured density (``none'' means not reached even at $r=1$). Upper half, room-temperature"
                 r" densities as measured; lower half, all densities multiplied by the 77~K/room-temperature ratio"
                 r" measured at $40$~nm.}")
        L.append(r"\begin{ruledtabular}\begin{tabular}{llcccccccc}")
        L.append(r"$x$, $t$ & $\phi_B$ (eV) & $\delta\sigma$ & rms (\%) & strained & measured & bare ends &"
                 r" Shen charge & neutral & electron counting \\ \hline")
        for tr in ("as_measured", "scaled_to_77K"):
            for xs, t in (("0.25", "90"), ("0.35", "85"), ("0.45", "30")):
                for p, v in Hh[tr][xs]["phi"].items():
                    z = v["relaxed"][t]
                    rn = z["R_needed"]
                    cell = lambda k: ("%.2f" % rn[k]) if rn[k] is not None else "none"
                    L.append("%s, %s~nm & %s & %.2f & %.1f & %.2f & %.2f & %s & %s & %s & %s \\\\" % (
                        xs, t, p, v["dsig_cm2"] / 1e12, 100 * v["rms_log_misfit_coherent"],
                        z["n_coherent_model"] / 1e12, z["n_measured"] / 1e12, cell("bulk-terminated"),
                        cell(best), cell("neutral"), cell("electron counting")))
            if tr == "as_measured":
                L.append(r"\hline")
        L.append(r"\end{tabular}\end{ruledtabular}\end{table*}")
    if os.path.exists(os.path.join(R, "prediction.json")):
        P = J("prediction.json")
        L.append(r"\begin{table*}[t]\caption{\label{tab:pred}Interface charge of a fully strained"
                 r" layer, its change per unit relaxation $r$ for each line charge, and the charge of the"
                 r" fully relaxed interface with the line charge of the Shen series taken as bound, from"
                 r" Eq.~(2) of the Letter (\texttt{scripts/run\_prediction.py}). For a film under tension"
                 r" the bound and trapped readings coincide. Charges in $10^{13}$~cm$^{-2}$.}")
        L.append(r"\begin{ruledtabular}\begin{tabular}{llccccccc}")
        L.append(r"Interface & Constants & $\varepsilon_\mathrm{c}$ & strained & \multicolumn{4}{c}{change per unit $r$} & relaxed, \\")
        L.append(r" & & & & bare ends & bound & neutral & trapped & bound \\ \hline")
        for name, rows in P["cases"].items():
            for lab, r in rows.items():
                g = lambda k: "$%.2f$" % (r[k]["slope_cm2_per_unit_R"] / 1e13)
                tex = {"Al0.30Ga0.70N on GaN": "Al$_{0.30}$Ga$_{0.70}$N on GaN",
                       "Al0.22Ga0.78N on GaN": "Al$_{0.22}$Ga$_{0.78}$N on GaN",
                       "Al0.30Ga0.70N on GaN strained to AlN": "Al$_{0.30}$Ga$_{0.70}$N on GaN held at AlN"}.get(name, name)
                L.append("%s & %s & $%.4f$ & $%.2f$ & %s & %s & %s & %s & $%.2f$ \\\\" % (
                    tex, "PBEsol" if lab == "PBEsol" else "HSE", r["eps_c"], r["coherent_cm2"] / 1e13,
                    g("bare ends"), g("Shen fraction"), g("neutral"), g("trapped (Shen)"),
                    r["Shen fraction"]["relaxed_cm2"] / 1e13))
        L.append(r"\end{tabular}\end{ruledtabular}\end{table*}")
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "supp_tables.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    tables()
