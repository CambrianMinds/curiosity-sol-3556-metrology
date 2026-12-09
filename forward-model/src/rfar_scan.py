"""Appendix A sensitivity diagnostics for Curiosity Sol 3556 forward modeling:

1. Fixed-R_far profile scan (2.5 to 6.0 mm in 0.5 mm steps) on perp_frustum_flat_lommel
   evaluating pixel radiance RMS, chi2_red, PSF-adjusted AIC_eff, closed-loop A/B/C/D
   metrology, and zero-shape-refit Mastcam-34 stereo correlations.
2. Analytic regular-polygon RMS/sagitta bounds on the 35-station near arc (R ~ 20.03 px,
   175 deg span) against the observed 0.162 px near-ellipse RMS.
3. Empirical 2D residual spatial autocorrelation area (A_emp) sensitivity check relative
   to the Satterthwaite optical-PSF correlation area (A_psf = 4.27 px).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

import cahvor
import closed_loop_metrology as clm
import fit
import io_pds
import masks
import photometry
import stereo_project as sp


class FixedRfarParameterizer(fit.SceneParameterizer):
    """SceneParameterizer for perp_frustum with r_far held fixed (k=14 free parameters)."""

    def __init__(self, r_far_m: float, init_pose: Dict[str, np.ndarray | float]) -> None:
        super().__init__(kind="perp_frustum", init_pose=init_pose, brdf="lommel_seeliger", use_berm=False)
        self.r_far_fixed_m = float(r_far_m)
        idx = self.names.index("r_far")
        self.names.pop(idx)
        self.x0 = np.delete(self.x0, idx)
        self.lb = np.delete(self.lb, idx)
        self.ub = np.delete(self.ub, idx)

    def unpack(self, x: np.ndarray):
        body, reg, phot = super().unpack(x)
        body.r_far = self.r_far_fixed_m
        return body, reg, phot


def compute_polygon_bounds(radius_px: float = 20.0290) -> List[Dict[str, float | int]]:
    """Exact RMS and peak-to-valley sagitta of regular n-gons vs. a circle of radius_px.

    For a regular n-gon with circumradius R, the radial profile over one facet theta in [-pi/n, pi/n]
    is r(theta) = R * cos(pi/n) / cos(theta), which has peak-to-valley sagitta R*(1 - cos(pi/n))
    and minimum-RMS radial deviation relative to its best-fit mean circle.
    """
    rows: List[Dict[str, float | int]] = []
    for n in (4, 5, 6, 8, 12):
        half_ang = np.pi / n
        th = np.linspace(-half_ang, half_ang, 4001)
        r_poly = radius_px * np.cos(half_ang) / np.cos(th)
        sagitta_px = float(radius_px * (1.0 - np.cos(half_ang)))
        # Best-fit circle radius minimizes RMS(r_poly - r_mean)
        rms_px = float(np.sqrt(np.mean((r_poly - np.mean(r_poly)) ** 2)))
        rows.append({
            "n_sides": n,
            "sagitta_px": sagitta_px,
            "rms_px": rms_px,
            "rms_mm": rms_px * 0.293,
        })
    return rows


def compute_empirical_corr_sensitivity(out_dir: Path) -> Dict:
    """Compute empirical 2D residual spatial autocorrelation area (lag <= 6) and adjusted dAIC."""
    renders = np.load(out_dir / "renders.npz")
    fit_res = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    rgb_res = json.loads((out_dir / "rgb_spectral_results.json").read_text(encoding="utf-8"))

    obs = renders["observed"]
    fit_mask = renders["fit_mask"].astype(bool)

    def empirical_corr_area(resid_2d: np.ndarray, mask: np.ndarray, max_lag: int = 6) -> float:
        vals = resid_2d[mask]
        mu = float(np.mean(vals))
        var = float(np.mean((vals - mu) ** 2))
        centered = np.where(mask, resid_2d - mu, 0.0)
        total_sq = 0.0
        for dy in range(-max_lag, max_lag + 1):
            for dx in range(-max_lag, max_lag + 1):
                y1 = slice(max(0, dy), resid_2d.shape[0] + min(0, dy))
                y2 = slice(max(0, -dy), resid_2d.shape[0] + min(0, -dy))
                x1 = slice(max(0, dx), resid_2d.shape[1] + min(0, dx))
                x2 = slice(max(0, -dx), resid_2d.shape[1] + min(0, -dx))
                m_ov = mask[y1, x1] & mask[y2, x2]
                if int(m_ov.sum()) < 50:
                    continue
                cov = float(np.mean(centered[y1, x1][m_ov] * centered[y2, x2][m_ov]))
                rho = cov / var
                total_sq += rho * rho
        return total_sq

    a_emp_fru_berm = empirical_corr_area(renders["perp_frustum_berm_lommel"] - obs, fit_mask)
    a_emp_fru_flat = empirical_corr_area(renders["perp_frustum_flat_lommel"] - obs, fit_mask)
    a_emp_cyl_flat = empirical_corr_area(renders["perp_cylinder_flat_lommel"] - obs, fit_mask)

    c_fru = fit_res["perp_frustum_berm_lommel"]["chi2"]
    c_cyl = fit_res["perp_cylinder_flat_lommel"]["chi2"]
    c_ell = fit_res["ellipsoid_flat_lommel"]["chi2"]
    dchi2_rgb = rgb_res["perp_frustum_berm_lommel"]["delta_chi2_h0_minus_h1"]

    return {
        "a_psf_satterthwaite_px": float(fit.psf_correlation_area_px(fit.INSTRUMENT_PSF_SIGMA_PX)),
        "a_emp_frustum_berm_px": a_emp_fru_berm,
        "a_emp_frustum_flat_px": a_emp_fru_flat,
        "a_emp_cylinder_flat_px": a_emp_cyl_flat,
        "daic_ell_vs_fru_at_a_emp_fru": float((c_ell - c_fru) / a_emp_fru_berm + 2.0 * (15 - 18)),
        "daic_ell_vs_fru_at_a_emp_cyl": float((c_ell - c_fru) / a_emp_cyl_flat + 2.0 * (15 - 18)),
        "daic_ell_vs_cyl_at_a_emp_fru": float((c_ell - c_cyl) / a_emp_fru_berm + 2.0 * (15 - 14)),
        "daic_ell_vs_cyl_at_a_emp_cyl": float((c_ell - c_cyl) / a_emp_cyl_flat + 2.0 * (15 - 14)),
        "rgb_daic_at_3xa_emp_fru": float(dchi2_rgb / (3.0 * a_emp_fru_berm) - 4.0),
    }


def run_rfar_scan(out_dir: Path, reuse_scan_json: Path | None = None) -> Dict:
    """Run (or package) the fixed-R_far profile scan plus polygon and empirical-correlation checks."""
    if reuse_scan_json is not None and reuse_scan_json.is_file():
        scan_rows = json.loads(reuse_scan_json.read_text(encoding="utf-8"))
    else:
        t_start = time.perf_counter()
        crop = io_pds.load_drxx_crop()
        geom = io_pds.load_camera_geometry()
        rad_meta = io_pds.load_step3_radiometry()
        stations = io_pds.load_boundary_stations()
        fit_results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
        stereo_meta = json.loads((io_pds.CURIOSITY_DIR / "sources" / "stereo-check.json").read_text(encoding="utf-8"))

        cam = geom["camera"]
        sun = geom["sun_dir"]
        noise_sigma = float(rad_meta["soil_background_highfreq_noise_std_rad"])
        mask_dict = masks.build_fit_mask(crop["u"], crop["v"], crop["lum_rad"], stations, rad_rgb=crop["rad_rgb"])
        fit_mask = mask_dict["fit_mask"]
        crop_bounds = (crop["x0"], crop["x1"], crop["y0"], crop["y1"])
        init_pose = cahvor.compute_initial_cylinder_pose(cam, sun)

        stereo_frames = []
        locked_shifts = [(-0.75, +2.25), (+0.50, +2.50)]
        for pair, lshift in zip(stereo_meta["pairs"], locked_shifts):
            prod = pair["product"]
            cam_l = {k: np.asarray(v, dtype=np.float64) if isinstance(v, list) else v for k, v in pair["camera"].items()}
            u_c, v_c = cahvor.cahvor_project_3d(init_pose["p_near"], cam_l)
            cx, cy = int(round(float(u_c))), int(round(float(v_c)))
            x0_l, x1_l, y0_l, y1_l = cx - 22, cx + 22, cy - 20, cy + 20
            obs_rgb_l, obs_l = sp.load_left_crop(prod, x0_l, x1_l, y0_l, y1_l, int(cam_l["width"]), int(cam_l["height"]))
            valid_l = np.all(obs_rgb_l > 0.0, axis=2)
            rays_l, _, _ = cahvor.build_supersampled_rays(x0_l, x1_l, y0_l, y1_l, cam_l, ss=6)
            stereo_frames.append((prod, cam_l, obs_l, valid_l, rays_l, y1_l - y0_l, x1_l - x0_l, lshift))

        base_frustum = fit_results["perp_frustum_flat_lommel"]
        full_param = fit.SceneParameterizer(kind="perp_frustum", init_pose=init_pose, brdf="lommel_seeliger", use_berm=False)
        rfar_idx = full_param.names.index("r_far")
        x_warm = np.delete(np.asarray(base_frustum["x_opt"], dtype=np.float64), rfar_idx)

        scan_rows = []
        for rfar_mm in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
            param = FixedRfarParameterizer(rfar_mm * 1e-3, init_pose)
            res = fit.fit_single_model(
                crop["lum_rad"],
                fit_mask,
                cam,
                sun,
                crop_bounds,
                param,
                noise_sigma=noise_sigma,
                ss_opt=3,
                ss_eval=6,
                max_nfev=60,
                x_init=x_warm,
            )
            x_warm = np.asarray(res["x_opt"], dtype=np.float64)
            m = clm.evaluate_image_metrology(res["rendered"], crop["x0"], crop["y0"])

            body, reg, phot = param.unpack(x_warm)
            st_r = []
            for prod, cam_l, obs_l, valid_l, rays_l, hl, wl, lshift in stereo_frames:
                phot_l = photometry.PhotometrySpec(
                    albedo_obj=phot.albedo_obj,
                    albedo_soil=phot.albedo_soil,
                    sky_frac=phot.sky_frac,
                    brdf=phot.brdf,
                    roughness=phot.roughness,
                    psf_sigma_px=0.65,
                )
                pred_l = photometry.render_forward_image(cam_l["C"], rays_l, hl, wl, 6, sun, body, reg, phot_l)["radiance"]
                st = sp.best_subpixel_correlation(obs_l, pred_l, valid_mask=valid_l, fixed_shift=lshift)
                st_r.append(st["r_fixed_shift"])

            r_near_mm = res["body_dict"]["r_near_mm"]
            L_mm = res["body_dict"]["length_mm"]
            scan_rows.append({
                "r_far_mm": rfar_mm,
                "r_near_mm": r_near_mm,
                "length_mm": L_mm,
                "half_angle_deg": float(np.degrees(np.arctan2(r_near_mm - rfar_mm, L_mm))),
                "rms_rad": res["rms_rad"],
                "chi2_red": res["chi2_red"],
                "aic": res["aic"],
                "aic_eff": res["aic_eff"],
                "near_b_over_a": m["near_b_over_a"],
                "near_rms_px": m["near_rms_px"],
                "far_6anchor_test_rms_px": m["far_6anchor_test_rms_px"],
                "dorsal_theta_deg": m["dorsal_theta_deg"],
                "ventral_theta_deg": m["ventral_theta_deg"],
                "lateral_shift_px": m["lateral_shift_px"],
                "stereo_f1_r": st_r[0],
                "stereo_f2_r": st_r[1],
                "bound_hits": res["bound_hits"],
            })
        print(f"Completed R_far scan in {time.perf_counter() - t_start:.1f}s.")

    min_aic_eff = min(r["aic_eff"] for r in scan_rows)
    for r in scan_rows:
        r["delta_aic_eff"] = float(r["aic_eff"] - min_aic_eff)

    payload = {
        "rfar_scan": scan_rows,
        "polygon_bounds_R20_029px": compute_polygon_bounds(20.0290),
        "empirical_autocorr_sensitivity": compute_empirical_corr_sensitivity(out_dir),
    }
    (out_dir / "rfar_scan_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_rfar_scan(Path(__file__).resolve().parents[1] / "outputs")
