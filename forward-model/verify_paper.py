"""Self-contained verification of all numerical values in 3556-forward-model.tex
against the frozen JSON outputs in forward-model/outputs/.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIGS = ROOT / "paper-figures"
TEX = ROOT / "3556-forward-model.tex"


def main() -> None:
    # 1. Verify required vector PDF figures exist
    for fig in (
        "radiance-comparison.pdf",
        "model-selection.pdf",
        "rgb-spectral.pdf",
        "stereo-projection.pdf",
        "rfar-profile.pdf",
        "soil-collar.pdf",
    ):
        assert (FIGS / fig).is_file(), f"Missing paper figure: {fig}"

    tex_text = TEX.read_text(encoding="utf-8")
    fit_res = json.loads((OUT / "fit_results.json").read_text(encoding="utf-8"))
    cl_res = json.loads((OUT / "closed_loop_metrology.json").read_text(encoding="utf-8"))
    rgb_res = json.loads((OUT / "rgb_spectral_results.json").read_text(encoding="utf-8"))
    st_res = json.loads((OUT / "stereo_projection_results.json").read_text(encoding="utf-8"))

    # 2. Verify all 10 radiance-fit models
    min_aic = min(v["aic"] for v in fit_res.values())
    min_aic_eff = min(v["aic_eff"] for v in fit_res.values())
    assert len(fit_res) == 10
    for key, v in fit_res.items():
        assert v["n_px"] == 3828
        rms_s = f"{v['rms_rad']:.5f}"
        c2_s = f"{v['chi2_red']:.2f}"
        aic_s = f"{v['aic']:,.1f}"
        daic_s = f"+{v['aic'] - min_aic:,.0f}" if v["aic"] > min_aic else "0"
        daic_eff_s = f"+{v['aic_eff'] - min_aic_eff:,.0f}" if v["aic_eff"] > min_aic_eff else "0"
        assert rms_s in tex_text, f"Missing RMS {rms_s} for {key}"
        assert c2_s in tex_text, f"Missing chi2_red {c2_s} for {key}"
        assert aic_s in tex_text, f"Missing AIC {aic_s} for {key}"
        assert daic_s in tex_text, f"Missing dAIC {daic_s} for {key}"
        assert daic_eff_s in tex_text, f"Missing dAIC_eff {daic_eff_s} for {key}"

    # 3. Verify closed-loop metrology table values
    for key in (
        "observed",
        "perp_cylinder_flat_lommel",
        "perp_cylinder_flat_lambert",
        "hollow_cylinder_flat_lommel",
        "perp_frustum_flat_lommel",
        "perp_frustum_berm_lommel",
        "oblique_cylinder_flat_lommel",
        "ellipsoid_flat_lommel",
    ):
        m = cl_res[key]
        assert f"{m['dorsal_theta_deg']:.2f}" in tex_text, f"Missing C_deg for {key}"
        assert f"{m['ventral_theta_deg']:.2f}" in tex_text, f"Missing D_deg for {key}"
        assert f"{m['near_b_over_a']:.4f}" in tex_text, f"Missing b/a for {key}"
        assert f"{m['near_rms_px']:.3f}" in tex_text, f"Missing A_rms for {key}"
        assert f"{m['far_6anchor_test_rms_px']:.3f}" in tex_text, f"Missing B_test for {key}"

    # 4. Verify RGB spectral table values
    for key, v in rgb_res.items():
        h1 = v["h1_independent_rgb"]
        assert f"{h1['chi2_red']:.2f}" in tex_text, f"Missing RGB chi2_red for {key}"
        assert f"+{v['delta_aic_h0_minus_h1']:,.1f}" in tex_text, f"Missing RGB dAIC for {key}"
        assert f"+{v['delta_aic_eff_bayer_psf']:,.1f}" in tex_text, f"Missing RGB dAIC_eff for {key}"
        assert f"{h1['obj_ratios']['R/B']:.3f}" in tex_text, f"Missing Obj R/B for {key}"
        assert f"{h1['soil_ratios']['R/B']:.3f}" in tex_text, f"Missing Soil R/B for {key}"

    # 5. Verify Mastcam-34 stereo table values
    f1, f2 = "3556ML1025170721006376C00", "3556ML1025170731006377C00"
    for key in (
        "perp_frustum_flat_lommel",
        "oblique_cylinder_flat_lommel",
        "perp_frustum_berm_lommel",
        "perp_cylinder_flat_lommel",
        "ellipsoid_flat_lommel",
    ):
        s1 = st_res[f1]["models"][key]
        s2 = st_res[f2]["models"][key]
        assert f"{s1['r_aligned']:.3f}" in tex_text, f"Missing F1 r for {key}"
        assert f"{s1['rms_aligned']:.5f}" in tex_text, f"Missing F1 RMS for {key}"
        assert f"{s2['r_aligned']:.3f}" in tex_text, f"Missing F2 r for {key}"
        assert f"{s2['rms_aligned']:.5f}" in tex_text, f"Missing F2 RMS for {key}"

    # 6. Verify Appendix A (R_far profile scan, polygon bounds, empirical autocorr)
    rfar_res = json.loads((OUT / "rfar_scan_results.json").read_text(encoding="utf-8"))
    for row in rfar_res["rfar_scan"]:
        assert f"{row['rms_rad']:.5f}" in tex_text, f"Missing R_far scan RMS for {row['r_far_mm']}"
        assert f"{row['far_6anchor_test_rms_px']:.3f}" in tex_text, f"Missing R_far B_6anc for {row['r_far_mm']}"
    for p in rfar_res["polygon_bounds_R20_029px"]:
        assert f"{p['rms_px']:.3f}" in tex_text, f"Missing polygon RMS for n={p['n_sides']}"
    emp = rfar_res["empirical_autocorr_sensitivity"]
    assert f"{emp['a_emp_frustum_berm_px']:.2f}" in tex_text
    assert f"{emp['a_emp_cylinder_flat_px']:.2f}" in tex_text
    assert f"+{emp['rgb_daic_at_3xa_emp_fru']:.1f}" in tex_text

    # 7. Verify Appendix B (constant-diameter cylinder + localized soil collar)
    sc_res = json.loads((OUT / "soil_collar_results.json").read_text(encoding="utf-8"))
    assert f"{sc_res['rms_rad']:.5f}" in tex_text
    assert f"{sc_res['chi2_red']:.2f}" in tex_text
    assert f"{sc_res['aic']:,.1f}" in tex_text
    assert f"{sc_res['aic_eff']:,.1f}" in tex_text
    assert f"{sc_res['closed_loop']['far_6anchor_test_rms_px']:.3f}" in tex_text
    assert f"{sc_res['stereo']['F1_r']:.3f}" in tex_text
    assert f"{sc_res['stereo']['F2_r']:.3f}" in tex_text

    print("ALL FORWARD-MODEL PAPER METRICS AND VECTOR FIGURES VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
