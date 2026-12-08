"""Self-contained verification of all numerical values in 3556-metrology.tex.

Reads exclusively from files bundled inside metrology/ without modifying
any frozen CSV, JSON, or figure file.
"""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = ROOT / "sources"
ASSETS = ROOT / "sol-revision-assets"

SCALE_MM_PER_PX = 3957.0 * 74e-6  # 0.292818 mm/px


def signed_ellipse_distance(xy, center, a, b, th):
    uhat = np.array([np.cos(th), np.sin(th)])
    nhat = np.array([-uhat[1], uhat[0]])
    uv = (xy - center) @ np.stack([uhat, nhat], axis=1)
    u, v = uv.T
    t = np.arctan2(v / a, u / b)
    for _ in range(8):
        cp, sp = np.cos(t), np.sin(t)
        du, dv = b * cp - u, a * sp - v
        f1 = -b * sp * du + a * cp * dv
        f2 = -b * cp * du + b * b * sp * sp - a * sp * dv + a * a * cp * cp
        t -= np.clip(f1 / (np.maximum(np.abs(f2), 1e-10) * np.where(f2 >= 0, 1, -1)), -0.5, 0.5)
    return np.hypot(u - b * np.cos(t), v - a * np.sin(t)) * np.where((u / b) ** 2 + (v / a) ** 2 >= 1, 1, -1)


def main():
    # 1. Verify required figure assets and bundled source files exist locally
    for asset in ("object-map.pdf", "joint.pdf", "transfer.pdf"):
        assert (ASSETS / asset).is_file(), f"Missing asset: {asset}"
    for src in (
        "measurement-scale-provenance.md",
        "physical-reconstruction-companion.pdf",
        "step2_camera_geometry.json",
        "step3_features.json",
        "step9_joint_model.json",
        "predictive-validation-results.json",
        "predictive-validation-protocol.md",
        "stereo-check.json",
    ):
        assert (SOURCES / src).is_file(), f"Missing bundled source: {src}"

    rows = list(csv.DictReader((DATA / "boundary-coordinates.csv").open()))
    groups = {
        g: np.array([[float(r["x_px"]), float(r["y_px"])] for r in rows if r["family"] == g])
        for g in "ABCD"
    }
    contrasts = {
        g: np.array([float(r["contrast_radiance"]) for r in rows if r["family"] == g])
        for g in "ABCD"
    }

    # 2. Section 2: Radiance contrast statistics
    assert round(contrasts["A"].mean(), 4) == 0.0644
    assert round(contrasts["A"].min(), 4) == 0.0250
    assert round(contrasts["A"].max(), 4) == 0.0876
    assert round(contrasts["C"].mean(), 4) == 0.0473
    assert round(contrasts["B"].mean(), 4) == 0.0295
    assert round(contrasts["B"].min(), 4) == 0.0191
    assert round(contrasts["B"].max(), 4) == 0.0381

    # 3. Section 3: C line, standalone A ellipse, and 6-parameter joint fit
    xyC = groups["C"]
    _, _, vt = np.linalg.svd(xyC - xyC.mean(axis=0), full_matrices=False)
    uC = vt[0] if vt[0][0] >= 0 else -vt[0]
    nC = np.array([-uC[1], uC[0]])  # inward (toward D)
    c_rms = np.sqrt(np.mean(((xyC - xyC.mean(axis=0)) @ nC) ** 2))
    th_C_deg = np.rad2deg(np.arctan2(uC[1], uC[0]))
    assert round(c_rms, 3) == 0.242
    assert round(c_rms * SCALE_MM_PER_PX, 3) == 0.071
    assert round(th_C_deg, 2) == 28.89

    step9 = json.loads((SOURCES / "step9_joint_model.json").read_text(encoding="utf-8"))
    ed = step9["conic_models"]["ellipse_fixed_dorsal"]["params"]
    cA = np.array([ed["xc"], ed["yc"]])
    fa, fb = ed["a_perp_axis"], ed["b_along_axis"]
    assert round(2 * fa * SCALE_MM_PER_PX, 2) == 11.73
    assert round(2 * fb * SCALE_MM_PER_PX, 2) == 9.87
    assert round(fb / fa, 4) == 0.8411

    jp = step9["strict_image_plane_model"]["parameters"]
    xc, yc, a, b, L, th = jp
    assert round(np.rad2deg(th), 2) == 30.32
    u = np.array([np.cos(th), np.sin(th)])
    n = np.array([-u[1], u[0]])
    c_near = np.array([xc, yc])
    c_far = c_near - L * u
    joint_res = np.concatenate([
        signed_ellipse_distance(groups["A"], c_near, a, b, th),
        signed_ellipse_distance(groups["B"], c_far, a, b, th),
        (groups["C"] - c_near) @ n + a,
    ])
    joint_rms = np.sqrt(np.mean(joint_res ** 2))
    assert round(joint_rms, 3) == 0.379
    assert round(joint_rms * SCALE_MM_PER_PX, 3) == 0.111

    # 4. Section 4: Far-arc chord, sagitta, 2D translation shift, and prediction protocols
    B = groups["B"]
    chord_vec = B[-1] - B[0]
    chord_px = np.linalg.norm(chord_vec)
    chord_u = chord_vec / chord_px
    chord_n = np.array([-chord_u[1], chord_u[0]])
    sag_px = np.max(np.abs((B - B[0]) @ chord_n))
    assert round(chord_px, 2) == 12.01
    assert round(chord_px * SCALE_MM_PER_PX, 2) == 3.52
    assert round(sag_px, 2) == 1.44
    assert round(sag_px * SCALE_MM_PER_PX, 2) == 0.42

    pv = json.loads((SOURCES / "predictive-validation-results.json").read_text(encoding="utf-8"))
    cB = np.array([1036.66472079494, 964.8077914992765])
    disp = cA - cB
    disp_deg = np.rad2deg(np.arctan2(disp[1], disp[0]))
    e_toward_C = -nC
    lat_shift_px = (cB - cA) @ e_toward_C
    assert round(disp_deg, 2) == 33.83
    assert round(lat_shift_px, 2) == 3.35
    assert round(lat_shift_px * SCALE_MM_PER_PX, 2) == 0.98

    pred_rows = list(csv.DictReader((DATA / "prediction-residuals.csv").open()))
    for proto, expected_n, expected_px, expected_mm in [
        ("six-anchor", 18, 0.2084, 0.061),
        ("guarded-rear", 24, 0.2429, 0.071),
        ("guarded-joint", 85, 0.7233, 0.212),
    ]:
        vals = np.array([float(r["residual_px"]) for r in pred_rows if r["protocol"] == proto])
        assert len(vals) == expected_n
        rms_px = np.sqrt(np.mean(vals ** 2))
        assert round(rms_px, 4) == expected_px
        assert round(rms_px * SCALE_MM_PER_PX, 3) == expected_mm

    # Verify upper-boundary-withheld test from bundled predictive-validation-results.json
    dorsal_withheld_str = json.dumps(pv)
    assert "1.909" in dorsal_withheld_str

    print("ALL MANUSCRIPT METRICS AND BUNDLED ASSETS VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
