"""Checks of scripts/run_hole_gas.py (hole gases at relaxing GaN/AlN)."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def test_hole_gas_numbers_follow_from_the_prediction():
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_hole_gas.py")], check=True,
                   capture_output=True)
    hg = json.load(open(os.path.join(ROOT, "results", "hole_gas.json")))
    pred = json.load(open(os.path.join(ROOT, "results", "prediction.json")))["cases"]["GaN on AlN"]
    for const in ("PBEsol", "HSE"):
        c, h = pred[const], hg["cases"][const]
        for name in ("bare ends", "Shen fraction", "neutral", "trapped (Shen)"):
            # fully relaxed value equals the one of run_prediction.py
            assert abs(h[name]["at_r1_1e13"] * 1e13 - c[name]["relaxed_cm2"]) < 1e3
            # linear in r
            mid = (c["coherent_cm2"] + hg["r_cao"] * c[name]["slope_cm2_per_unit_R"]) / 1e13
            assert abs(h[name]["at_r_cao_1e13"] - mid) < 1e-12
    # a compressed layer: bare ends remove more negative charge than any other case
    for const in ("PBEsol", "HSE"):
        s = {k: hg["cases"][const][k]["slope_1e13"] for k in ("bare ends", "Shen fraction", "neutral",
                                                               "trapped (Shen)")}
        assert s["bare ends"] > s["Shen fraction"] > s["neutral"] > s["trapped (Shen)"] > 0
    # with the HSE constants bare ends turn the charge positive before full relaxation
    r0 = hg["cases"]["HSE"]["bare ends"]["r_zero"]
    assert 0 < r0 < 1
