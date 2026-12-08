"""Closed-loop A/B/C/D metrology validation on synthetic forward-rendered images.

Runs transverse error-function extractors (dorsal C erf, ventral D erf), radial near-arc
extractor (A radial erf), and threshold-free radial far-arc extractor (B radial erf, suitable for
arbitrary synthetic render brightness levels without relying on a fixed 0.086 radiance isocontour
or the [1040, 945] isolated sensor-pixel patch used in the primary metrology archive), plus an
auxiliary 0.086-isocontour check on the patched observed DRXX image.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import curve_fit, least_squares
from scipy.special import erf

import io_pds


def erf_edge(s: np.ndarray, i_low: float, i_high: float, s0: float, sigma: float) -> np.ndarray:
    return i_low + 0.5 * (i_high - i_low) * (1.0 + erf((s - s0) / (np.sqrt(2.0) * sigma)))


def extract_transverse_edges(
    img_crop: np.ndarray,
    x0: int,
    y0: int,
    p_start: Tuple[float, float],
    p_end: Tuple[float, float],
    n_stations: int = 26,
    half_width: float = 3.5,
    n_samples: int = 71,
    grad_sign: int = 1,
) -> np.ndarray:
    """Exact transverse erf/gradient-peak edge extraction matching step3_feature_extraction.py."""
    ps = np.asarray(p_start, dtype=np.float64)
    pe = np.asarray(p_end, dtype=np.float64)
    t_vec = pe - ps
    t_hat = t_vec / np.linalg.norm(t_vec)
    n_hat = np.array([-t_hat[1], t_hat[0]])
    s_grid = np.linspace(-half_width, half_width, n_samples)
    ds = s_grid[1] - s_grid[0]
    u_fracs = np.linspace(0.0, 1.0, n_stations)

    pts = []
    for u in u_fracs:
        base = ps + u * t_vec
        xs = base[0] + s_grid * n_hat[0] - x0
        ys = base[1] + s_grid * n_hat[1] - y0
        prof = map_coordinates(img_crop, [ys, xs], order=1, mode="nearest")
        prof_s = gaussian_filter(prof, sigma=0.65 / ds)
        grad = np.gradient(prof_s, ds) * grad_sign
        central = np.where(np.abs(s_grid) <= max(2.5, half_width - 1.0))[0]
        k_max = int(central[np.argmax(grad[central])])
        if 1 <= k_max < len(s_grid) - 1:
            gm1, g0, gp1 = grad[k_max - 1], grad[k_max], grad[k_max + 1]
            denom = gm1 - 2.0 * g0 + gp1
            off = np.clip(0.5 * (gm1 - gp1) / denom, -1.0, 1.0) if abs(denom) > 1e-12 else 0.0
            s_grad = float(s_grid[k_max] + off * ds)
        else:
            s_grad = float(s_grid[k_max])

        loc = np.abs(s_grid - s_grad) <= 2.2
        s_sub, p_sub = s_grid[loc], prof[loc]
        p0 = [p_sub[0], p_sub[-1], s_grad, 0.8]
        bounds = (
            [min(p_sub) - 0.05, min(p_sub) - 0.05, s_grad - 1.2, 0.2],
            [max(p_sub) + 0.05, max(p_sub) + 0.05, s_grad + 1.2, 2.5],
        )
        try:
            popt, _ = curve_fit(erf_edge, s_sub, p_sub, p0=p0, bounds=bounds, maxfev=1500)
            s_best = float(popt[2]) if abs(popt[2] - s_grad) <= 0.8 else s_grad
        except Exception:
            s_best = s_grad
        pts.append(base + s_best * n_hat)
    return np.asarray(pts, dtype=np.float64)


def extract_radial_arc(
    img_crop: np.ndarray,
    x0: int,
    y0: int,
    center_xy: Tuple[float, float],
    angles_deg: List[float],
    r_min: float,
    r_max: float,
    grad_sign: int = 1,
    n_samples: int = 121,
) -> np.ndarray:
    """Radial erf/gradient edge extraction for near arc A (dark->bright, +1) or far arc B (bright->dark, -1)."""
    cx, cy = center_xy
    r_grid = np.linspace(r_min, r_max, n_samples)
    dr = r_grid[1] - r_grid[0]
    pts = []
    for ang in angles_deg:
        rad = np.radians(ang)
        dx, dy = np.cos(rad), np.sin(rad)
        xs = cx + r_grid * dx - x0
        ys = cy + r_grid * dy - y0
        prof = map_coordinates(img_crop, [ys, xs], order=1, mode="nearest")
        prof_s = gaussian_filter(prof, sigma=0.75 / dr)
        grad = np.gradient(prof_s, dr) * grad_sign
        k_max = int(np.argmax(grad))
        if 1 <= k_max < len(r_grid) - 1:
            gm1, g0, gp1 = grad[k_max - 1], grad[k_max], grad[k_max + 1]
            denom = gm1 - 2.0 * g0 + gp1
            off = np.clip(0.5 * (gm1 - gp1) / denom, -1.0, 1.0) if abs(denom) > 1e-12 else 0.0
            r_grad = float(r_grid[k_max] + off * dr)
        else:
            r_grad = float(r_grid[k_max])

        loc = np.abs(r_grid - r_grad) <= 3.0
        r_sub, p_sub = r_grid[loc], prof[loc]
        p0 = [p_sub[0], p_sub[-1], r_grad, 0.9]
        bounds = (
            [min(p_sub) - 0.02, min(p_sub) - 0.02, r_grad - 1.5, 0.2],
            [max(p_sub) + 0.02, max(p_sub) + 0.02, r_grad + 1.5, 2.8],
        )
        try:
            popt, _ = curve_fit(erf_edge, r_sub, p_sub, p0=p0, bounds=bounds, maxfev=1500)
            r_best = float(popt[2]) if abs(popt[2] - r_grad) <= 1.0 else r_grad
        except Exception:
            r_best = r_grad
        pts.append([cx + r_best * dx, cy + r_best * dy])
    return np.asarray(pts, dtype=np.float64)


def extract_far_arc_isocontour(
    img_crop: np.ndarray,
    x0: int,
    y0: int,
    center_xy: Tuple[float, float] = (1035.5, 951.2),
    angles_deg: List[float] | None = None,
    threshold: float = 0.086,
    patch_isolated_1040_945: bool = True,
) -> np.ndarray:
    """Reproduce the primary metrology report's 0.086-isocontour far-arc extraction (r_iso_px)."""
    if angles_deg is None:
        angles_deg = list(range(-170, -50, 5))
    work = img_crop.copy()
    if patch_isolated_1040_945:
        px, py = 1040 - x0, 945 - y0
        if 1 <= px < work.shape[1] - 1 and 0 <= py < work.shape[0]:
            work[py, px] = 0.5 * (work[py, px - 1] + work[py, px + 1])

    cx, cy = center_xy
    r_grid = np.linspace(3.0, 11.0, 161)  # dr = 0.05 px matching step3_features.json
    dr = r_grid[1] - r_grid[0]
    fallback = extract_radial_arc(work, x0, y0, center_xy, angles_deg, r_min=3.0, r_max=11.0, grad_sign=-1)
    pts = []
    for idx, ang in enumerate(angles_deg):
        rad = np.radians(ang)
        dx, dy = np.cos(rad), np.sin(rad)
        prof = map_coordinates(work, [cy + r_grid * dy - y0, cx + r_grid * dx - x0], order=1, mode="nearest")
        r_iso = None
        for k in range(len(r_grid) - 1):
            if prof[k] >= threshold and prof[k + 1] < threshold:
                r_iso = float(r_grid[k] + dr * (threshold - prof[k]) / (prof[k + 1] - prof[k]))
                break
        if r_iso is not None:
            pts.append([cx + r_iso * dx, cy + r_iso * dy])
        else:
            pts.append(fallback[idx].tolist())
    return np.asarray(pts, dtype=np.float64)


def fit_line_pca(pts: np.ndarray) -> Dict[str, float | np.ndarray]:
    mean = pts.mean(axis=0)
    d = pts - mean
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    u_hat = vt[0]
    if u_hat[0] < 0:
        u_hat = -u_hat
    n_hat = np.array([-u_hat[1], u_hat[0]])
    orth = d @ n_hat
    return {
        "mean": mean,
        "u_hat": u_hat,
        "n_hat": n_hat,
        "theta_deg": float(np.degrees(np.arctan2(u_hat[1], u_hat[0]))),
        "rms_px": float(np.sqrt(np.mean(orth ** 2))),
    }


def signed_ellipse_distance(pts: np.ndarray, c: np.ndarray, a: float, b: float, theta: float) -> np.ndarray:
    """Exact Appendix A signed orthogonal distance to ellipse (minor b along theta, major a perp)."""
    u_hat = np.array([np.cos(theta), np.sin(theta)])
    n_hat = np.array([-np.sin(theta), np.cos(theta)])
    d = pts - c[None, :]
    u = d @ u_hat
    v = d @ n_hat
    t = np.arctan2(v / max(a, 1e-6), u / max(b, 1e-6))
    for _ in range(10):
        ct, st = np.cos(t), np.sin(t)
        f = (b * ct - u) * (-b * st) + (a * st - v) * (a * ct)
        df = (b * st) ** 2 + (a * ct) ** 2 - (b * ct - u) * (b * ct) - (a * st - v) * (a * st)
        t = t - f / np.where(np.abs(df) > 1e-12, df, 1.0)
    dist = np.hypot(u - b * np.cos(t), v - a * np.sin(t))
    sign = np.where((u / b) ** 2 + (v / a) ** 2 - 1.0 >= 0.0, 1.0, -1.0)
    return sign * dist


def evaluate_image_metrology(img_crop: np.ndarray, x0: int, y0: int) -> Dict:
    """Run complete A/B/C/D extraction + dorsal-locked ellipse + 6-anchor far-arc transfer."""
    pts_c = extract_transverse_edges(img_crop, x0, y0, (1036.0, 947.2), (1068.5, 963.6), 26, grad_sign=1)
    pts_d = extract_transverse_edges(img_crop, x0, y0, (1033.2, 952.5), (1051.2, 989.5), 26, grad_sign=-1)

    angles_a = [150, 155, 160, 165, 170, 175, -180, -175, -170, -165, -160, -155, -150, -145, -140,
                -135, -130, -125, -120, -115, -110, -105, -100, -95, -90, -85, -80, -75, -70, -65,
                -60, -55, -50, -40, -35]
    pts_a = extract_radial_arc(img_crop, x0, y0, (1067.5, 985.0), angles_a, r_min=11.0, r_max=25.0, grad_sign=1)

    angles_b = list(range(-170, -50, 5))  # 24 stations matching B indices 0..23
    pts_b = extract_radial_arc(img_crop, x0, y0, (1035.5, 951.2), angles_b, r_min=3.0, r_max=11.0, grad_sign=-1)

    line_c = fit_line_pca(pts_c)
    line_d = fit_line_pca(pts_d)
    theta_c = np.radians(float(line_c["theta_deg"]))

    # Fit 4-parameter dorsal-locked near ellipse to A
    res_a = least_squares(
        lambda p: signed_ellipse_distance(pts_a, np.array([p[0], p[1]]), p[2], p[3], theta_c),
        x0=[1069.0, 986.5, 20.0, 16.8],
        bounds=([1055.0, 975.0, 12.0, 8.0], [1085.0, 1000.0, 28.0, 26.0]),
    )
    xc_a, yc_a, a_a, b_a = [float(v) for v in res_a.x]
    rms_a = float(np.sqrt(np.mean(res_a.fun ** 2)))

    # 6-anchor far-arc transfer (indices 0, 4, 8, 12, 16, 20 -> predict remaining 18)
    anchor_idx = [0, 4, 8, 12, 16, 20]
    test_idx = [i for i in range(len(pts_b)) if i not in anchor_idx]
    res_b = least_squares(
        lambda p: signed_ellipse_distance(pts_b[anchor_idx], np.array([p[0], p[1]]), a_a, b_a, theta_c),
        x0=[1036.7, 964.8],
        bounds=([1020.0, 950.0], [1055.0, 985.0]),
    )
    c_b = res_b.x
    test_resid = signed_ellipse_distance(pts_b[test_idx], c_b, a_a, b_a, theta_c)
    rms_b_test = float(np.sqrt(np.mean(test_resid ** 2)))

    # Lateral offset of c_b perpendicular to dorsal direction relative to c_a
    dc = np.array([xc_a, yc_a]) - c_b
    c2c_angle_deg = float(np.degrees(np.arctan2(dc[1], dc[0])))
    n_c = np.array([-np.sin(theta_c), np.cos(theta_c)])
    lateral_shift_px = float(np.dot(c_b - np.array([xc_a, yc_a]), n_c))

    return {
        "dorsal_theta_deg": float(line_c["theta_deg"]),
        "dorsal_rms_px": float(line_c["rms_px"]),
        "ventral_theta_deg": float(line_d["theta_deg"]),
        "ventral_rms_px": float(line_d["rms_px"]),
        "near_a_px": a_a,
        "near_b_px": b_a,
        "near_b_over_a": b_a / a_a,
        "near_rms_px": rms_a,
        "far_6anchor_test_rms_px": rms_b_test,
        "far_6anchor_pct_diam": 100.0 * rms_b_test / (2.0 * a_a),
        "c2c_angle_deg": c2c_angle_deg,
        "lateral_shift_px": lateral_shift_px,
        "pts_A": pts_a.tolist(),
        "pts_B": pts_b.tolist(),
        "pts_C": pts_c.tolist(),
        "pts_D": pts_d.tolist(),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    data = np.load(out_dir / "renders.npz")
    x0, y0 = io_pds.DEFAULT_CROP_X0, io_pds.DEFAULT_CROP_Y0

    mask_keys = {"observed", "fit_mask", "roi_mask", "pebble_mask", "zero_dn_mask"}
    keys = ["observed"] + [k for k in data.files if k not in mask_keys]
    summary = {}
    print(f"{'Image':32s} | {'C_deg':>6s} | {'D_deg':>6s} | {'b/a':>6s} | {'A_rms':>6s} | {'B_test':>6s} | {'c2c':>6s} | {'shift':>6s}")
    print("-" * 96)
    for k in keys:
        m = evaluate_image_metrology(data[k], x0, y0)
        entry = {kk: vv for kk, vv in m.items() if not kk.startswith("pts_")}
        if k == "observed":
            # Also record the 0.086-isocontour + [1040, 945] patch reference on observed DRXX
            pts_b_iso = extract_far_arc_isocontour(data[k], x0, y0, patch_isolated_1040_945=True)
            anchor_idx = [0, 4, 8, 12, 16, 20]
            test_idx = [i for i in range(len(pts_b_iso)) if i not in anchor_idx]
            th_c = np.radians(entry["dorsal_theta_deg"])
            res_b_iso = least_squares(
                lambda p: signed_ellipse_distance(
                    pts_b_iso[anchor_idx], np.array([p[0], p[1]]), entry["near_a_px"], entry["near_b_px"], th_c
                ),
                x0=[1036.7, 964.8],
                bounds=([1020.0, 950.0], [1055.0, 985.0]),
            )
            iso_resid = signed_ellipse_distance(
                pts_b_iso[test_idx], res_b_iso.x, entry["near_a_px"], entry["near_b_px"], th_c
            )
            entry["far_iso086_6anchor_test_rms_px"] = float(np.sqrt(np.mean(iso_resid ** 2)))
            diff_b = np.hypot(
                np.asarray(m["pts_B"])[:, 0] - pts_b_iso[:, 0],
                np.asarray(m["pts_B"])[:, 1] - pts_b_iso[:, 1],
            )
            entry["far_erf_vs_iso086_mean_diff_px"] = float(np.mean(diff_b))
        summary[k] = entry
        print(
            f"{k:32s} | {m['dorsal_theta_deg']:6.2f} | {m['ventral_theta_deg']:6.2f} | "
            f"{m['near_b_over_a']:6.4f} | {m['near_rms_px']:6.3f} | {m['far_6anchor_test_rms_px']:6.3f} | "
            f"{m['c2c_angle_deg']:6.2f} | {m['lateral_shift_px']:+6.2f}"
        )
    (out_dir / "closed_loop_metrology.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
