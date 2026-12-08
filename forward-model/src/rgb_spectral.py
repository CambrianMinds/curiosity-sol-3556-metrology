"""Joint 3-band RGB spectral forward modeling for Curiosity Sol 3556 (DRXX).

Tests whether the Sol 3556 object has a distinct spectral reflectance signature
compared to surrounding Martian regolith (H1: independent object vs. soil RGB albedos)
versus an achromatic scaling of identical dusty soil color (H0: shared RGB color vector).
Also checks per-band Martian skylight chromaticity and runs full joint RGB geometry refinement.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

import cahvor
import fit
import geometry
import io_pds
import masks
import photometry


def compute_basis_maps(
    cam_origin: np.ndarray,
    rays_flat: np.ndarray,
    height: int,
    width: int,
    ss: int,
    sun_dir: np.ndarray,
    body: geometry.BodySpec,
    regolith: geometry.RegolithSpec,
    phot: photometry.PhotometrySpec,
) -> Dict[str, np.ndarray]:
    """Trace geometry once and return PSF-convolved direct & skylight basis maps for object and soil."""
    n_rays = rays_flat.shape[0]
    origins = cam_origin[None, :]

    t_body, n_body, mat_body = geometry.intersect_body(origins, rays_flat, body)
    t_soil, n_soil = geometry.intersect_regolith(origins, rays_flat, regolith)

    hit_body = (t_body < t_soil) & (t_body < geometry.INF)
    hit_soil = (~hit_body) & (t_soil < geometry.INF)

    t_vis = np.where(hit_body, t_body, np.where(hit_soil, t_soil, geometry.INF))
    n_vis = np.where(hit_body[:, None], n_body, n_soil)
    mat_vis = np.where(hit_body, mat_body, np.where(hit_soil, 10, 0))

    p_hit = origins + t_vis[:, None] * rays_flat
    view_dirs = -rays_flat
    n_dot_l = np.einsum("ij,j->i", n_vis, sun_dir)
    n_dot_v = np.einsum("ij,ij->i", n_vis, view_dirs)

    in_shadow = np.zeros(n_rays, dtype=bool)
    check_mask = (mat_vis > 0) & (n_dot_l > 0.0)
    if np.any(check_mask):
        sh_origins = p_hit[check_mask] + 2e-5 * n_vis[check_mask]
        sh_dirs = np.broadcast_to(sun_dir[None, :], sh_origins.shape)
        t_sh_b, _, _ = geometry.intersect_body(sh_origins, sh_dirs, body)
        t_sh_s, _ = geometry.intersect_regolith(sh_origins, sh_dirs, regolith)
        in_shadow[check_mask] = (t_sh_b < geometry.INF) | (t_sh_s < geometry.INF)

    sun_vis = np.where((n_dot_l > 0.0) & (~in_shadow), 1.0, 0.0)
    brdf_obj = photometry._brdf_factor(n_dot_l, n_dot_v, n_vis, view_dirs, sun_dir, phot)
    brdf_soil = np.maximum(n_dot_l, 0.0)

    up_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    sky_hemi = 0.5 * (1.0 + np.clip(np.einsum("ij,j->i", n_vis, up_vec), -1.0, 1.0))
    sky_ao = np.where(mat_vis == 4, phot.cavity_ao * 0.5, sky_hemi)

    def to_native(arr: np.ndarray) -> np.ndarray:
        sharp = arr.reshape(height, ss, width, ss).mean(axis=(1, 3))
        if phot.psf_sigma_px > 1e-4:
            return gaussian_filter(sharp, sigma=phot.psf_sigma_px, mode="nearest")
        return sharp

    return {
        "obj_dir": to_native(np.where(hit_body, brdf_obj * sun_vis, 0.0)),
        "obj_sky": to_native(np.where(hit_body, sky_ao, 0.0)),
        "soil_dir": to_native(np.where(hit_soil, brdf_soil * sun_vis, 0.0)),
        "soil_sky": to_native(np.where(hit_soil, sky_ao, 0.0)),
        "body_frac": hit_body.reshape(height, ss, width, ss).mean(axis=(1, 3)),
        "shadow_frac": (hit_soil & in_shadow).reshape(height, ss, width, ss).mean(axis=(1, 3)),
    }


def estimate_band_noise(rad_rgb: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Estimate per-band high-frequency background noise std on surrounding valid (DN > 0) soil outside ROI."""
    sigmas = []
    valid_px = np.all(rad_rgb > 0.0, axis=2)
    bg = (~fit_mask) & valid_px
    for b in range(3):
        band = rad_rgb[:, :, b]
        hp = band - gaussian_filter(band, sigma=2.0)
        # Robust MAD estimator
        mad = float(np.median(np.abs(hp[bg] - np.median(hp[bg]))))
        sigmas.append(1.4826 * mad)
    return np.asarray(sigmas, dtype=np.float64)


def fit_spectral_models(
    rad_rgb: np.ndarray,
    fit_mask: np.ndarray,
    basis: Dict[str, np.ndarray],
    band_sigmas: np.ndarray,
    psf_sigma_px: float = fit.INSTRUMENT_PSF_SIGMA_PX,
) -> Dict:
    """Fit H0 (shared object/soil color) vs H1 (independent object vs soil RGB radiance factors)."""
    obs = np.stack([rad_rgb[:, :, c][fit_mask] for c in range(3)], axis=0)  # (3, N)
    od = basis["obj_dir"][fit_mask]
    os_ = basis["obj_sky"][fit_mask]
    sd = basis["soil_dir"][fit_mask]
    ss_ = basis["soil_sky"][fit_mask]
    n_total = obs.size

    # H1: independent rho_obj[3], rho_soil[3], sky_frac[3] -> 9 params
    def res_h1(p: np.ndarray) -> np.ndarray:
        ro, rs, fs = p[0:3], p[3:6], p[6:9]
        out = []
        for c in range(3):
            pred = ro[c] * (od + fs[c] * os_) + rs[c] * (sd + fs[c] * ss_)
            out.append((pred - obs[c]) / band_sigmas[c])
        return np.concatenate(out)

    p0_h1 = np.array([0.14, 0.12, 0.07, 0.07, 0.06, 0.035, 0.16, 0.14, 0.12])
    lb_h1 = np.array([0.01, 0.01, 0.005, 0.01, 0.01, 0.005, 0.02, 0.02, 0.02])
    ub_h1 = np.array([0.35, 0.35, 0.25, 0.25, 0.25, 0.15, 0.60, 0.60, 0.60])
    sol_h1 = least_squares(res_h1, p0_h1, bounds=(lb_h1, ub_h1))
    chi2_h1 = float(np.sum(sol_h1.fun ** 2))
    k_h1 = 9
    aic_h1 = chi2_h1 + 2.0 * k_h1
    bic_h1 = chi2_h1 + k_h1 * float(np.log(n_total))

    # H0: shared RGB color vector -> rho_obj[c] = alpha * rho_soil[c], sky_frac[3] -> 7 params
    def res_h0(p: np.ndarray) -> np.ndarray:
        alpha = p[0]
        rs = p[1:4]
        fs = p[4:7]
        out = []
        for c in range(3):
            pred = (alpha * rs[c]) * (od + fs[c] * os_) + rs[c] * (sd + fs[c] * ss_)
            out.append((pred - obs[c]) / band_sigmas[c])
        return np.concatenate(out)

    p0_h0 = np.array([2.0, 0.07, 0.06, 0.035, 0.16, 0.14, 0.12])
    lb_h0 = np.array([0.5, 0.01, 0.01, 0.005, 0.02, 0.02, 0.02])
    ub_h0 = np.array([5.0, 0.25, 0.25, 0.15, 0.60, 0.60, 0.60])
    sol_h0 = least_squares(res_h0, p0_h0, bounds=(lb_h0, ub_h0))
    chi2_h0 = float(np.sum(sol_h0.fun ** 2))
    k_h0 = 7
    aic_h0 = chi2_h0 + 2.0 * k_h0
    bic_h0 = chi2_h0 + k_h0 * float(np.log(n_total))

    # Reconstruct full 2D RGB images for H1
    ro, rs, fs = sol_h1.x[0:3], sol_h1.x[3:6], sol_h1.x[6:9]
    pred_rgb = np.zeros_like(rad_rgb)
    band_rms = []
    for c in range(3):
        pred_rgb[:, :, c] = ro[c] * (basis["obj_dir"] + fs[c] * basis["obj_sky"]) + rs[c] * (
            basis["soil_dir"] + fs[c] * basis["soil_sky"]
        )
        diff_c = pred_rgb[:, :, c][fit_mask] - obs[c]
        band_rms.append(float(np.sqrt(np.mean(diff_c * diff_c))))

    # Spectral color ratios
    obj_rg = float(ro[0] / ro[1])
    obj_rb = float(ro[0] / ro[2])
    obj_gb = float(ro[1] / ro[2])
    soil_rg = float(rs[0] / rs[1])
    soil_rb = float(rs[0] / rs[2])
    soil_gb = float(rs[1] / rs[2])
    rel_rgb = (ro / rs) / (ro[1] / rs[1])  # normalized to Green = 1.0

    # Bayer RGGB (1 physical photosite per RGB pixel -> factor 3) + 2D PSF spatial correlation adjustment
    psf_corr_area = fit.psf_correlation_area_px(psf_sigma_px)
    bayer_psf_factor = 3.0 * psf_corr_area
    delta_chi2 = chi2_h0 - chi2_h1
    delta_chi2_eff = delta_chi2 / bayer_psf_factor
    delta_aic_eff = delta_chi2_eff + 2.0 * (k_h0 - k_h1)

    return {
        "n_pixels_total": int(n_total),
        "n_spatial_pixels": int(fit_mask.sum()),
        "bayer_psf_corr_factor": float(bayer_psf_factor),
        "n_eff_bayer_psf": float(n_total) / bayer_psf_factor,
        "band_noise_sigma": band_sigmas.tolist(),
        "h1_independent_rgb": {
            "k": k_h1,
            "chi2": chi2_h1,
            "chi2_red": chi2_h1 / (n_total - k_h1),
            "aic": aic_h1,
            "bic": bic_h1,
            "albedo_obj_rgb": ro.tolist(),
            "albedo_soil_rgb": rs.tolist(),
            "sky_frac_rgb": fs.tolist(),
            "band_rms_rad": band_rms,
            "obj_ratios": {"R/G": obj_rg, "R/B": obj_rb, "G/B": obj_gb},
            "soil_ratios": {"R/G": soil_rg, "R/B": soil_rb, "G/B": soil_gb},
            "obj_over_soil_rgb": (ro / rs).tolist(),
            "obj_over_soil_norm_G": rel_rgb.tolist(),
        },
        "h0_shared_color": {
            "k": k_h0,
            "chi2": chi2_h0,
            "chi2_red": chi2_h0 / (n_total - k_h0),
            "aic": aic_h0,
            "bic": bic_h0,
            "alpha_obj_over_soil": float(sol_h0.x[0]),
        },
        "delta_chi2_h0_minus_h1": delta_chi2,
        "delta_aic_h0_minus_h1": aic_h0 - aic_h1,
        "delta_bic_h0_minus_h1": bic_h0 - bic_h1,
        "delta_chi2_eff_bayer_psf": delta_chi2_eff,
        "delta_aic_eff_bayer_psf": delta_aic_eff,
        "pred_rgb": pred_rgb,
    }


def run_rgb_analysis(out_dir: Path) -> Dict:
    fit_results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    crop = io_pds.load_drxx_crop()
    geom = io_pds.load_camera_geometry()
    stations = io_pds.load_boundary_stations()
    mask_dict = masks.build_fit_mask(
        crop["u"], crop["v"], crop["lum_rad"], stations, rad_rgb=crop["rad_rgb"]
    )
    fit_mask = mask_dict["fit_mask"]

    cam = geom["camera"]
    sun = geom["sun_dir"]
    init_pose = cahvor.compute_initial_cylinder_pose(cam, sun)
    crop_bounds = (crop["x0"], crop["x1"], crop["y0"], crop["y1"])
    rays_eval, _, _ = cahvor.build_supersampled_rays(*crop_bounds, cam, ss=6)
    band_sigmas = estimate_band_noise(crop["rad_rgb"], fit_mask)

    target_models = [
        "perp_frustum_berm_lommel",
        "perp_frustum_flat_lommel",
        "oblique_cylinder_flat_lommel",
        "perp_cylinder_berm_lommel",
        "perp_cylinder_flat_lommel",
        "ellipsoid_flat_lommel",
    ]

    summary: Dict[str, Dict] = {}
    pred_rgbs: Dict[str, np.ndarray] = {}

    print(f"Estimated per-band soil noise sigma (R, G, B): {np.round(band_sigmas, 5)}")
    print(f"{'Model':30s} | {'chi2_r(H1)':>10s} | {'dAIC(H0-H1)':>11s} | {'Obj R/B':>7s} | {'Soil R/B':>8s} | {'Obj/Soil (R,G,B) norm G'}")
    print("-" * 104)

    for label in target_models:
        if label not in fit_results:
            continue
        r = fit_results[label]
        param = fit.SceneParameterizer(
            kind=r["kind"], init_pose=init_pose, brdf=r["brdf"], use_berm=r["use_berm"]
        )
        body, reg, phot = param.unpack(np.asarray(r["x_opt"], dtype=np.float64))
        basis = compute_basis_maps(
            cam["C"], rays_eval, crop["height"], crop["width"], 6, sun, body, reg, phot
        )
        spec = fit_spectral_models(
            crop["rad_rgb"], fit_mask, basis, band_sigmas, psf_sigma_px=fit.INSTRUMENT_PSF_SIGMA_PX
        )
        pred_rgbs[label] = spec.pop("pred_rgb")
        summary[label] = spec

        h1 = spec["h1_independent_rgb"]
        rel = h1["obj_over_soil_norm_G"]
        print(
            f"{label:30s} | {h1['chi2_red']:10.2f} | {spec['delta_aic_h0_minus_h1']:+11.1f} | "
            f"{h1['obj_ratios']['R/B']:7.3f} | {h1['soil_ratios']['R/B']:8.3f} | "
            f"[{rel[0]:.3f}, {rel[1]:.3f}, {rel[2]:.3f}]"
        )

    (out_dir / "rgb_spectral_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate RGB Spectral Comparison Figure
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    obs_rgb = crop["rad_rgb"]
    scale = np.percentile(obs_rgb, 99.5, axis=(0, 1))
    obs_disp = np.clip(obs_rgb / scale[None, None, :], 0.0, 1.0) ** (1.0 / 1.4)

    best_cyl = "perp_cylinder_flat_lommel"
    best_fru = "perp_frustum_berm_lommel"

    fig = plt.figure(figsize=(13.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)

    x0, x1 = crop["x0"], crop["x1"]
    y0, y1 = crop["y0"], crop["y1"]
    extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]

    # Top row: Observed RGB, Frustum RGB, Cylinder RGB, Normalized Spectral Reflectance Plot
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(obs_disp, extent=extent, interpolation="nearest")
    ax0.set_title("Observed DRXX RGB\n(calibrated stretch)", fontsize=9.5, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    for col_i, (key, title) in enumerate([(best_fru, "Frustum (Berm, LS)\n3-Band RGB Render"), (best_cyl, "Cylinder (Flat, LS)\n3-Band RGB Render")], start=1):
        ax = fig.add_subplot(gs[0, col_i])
        disp = np.clip(pred_rgbs[key] / scale[None, None, :], 0.0, 1.0) ** (1.0 / 1.4)
        ax.imshow(disp, extent=extent, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    # Spectral bar comparison (Object vs Soil normalized to Green)
    ax_sp = fig.add_subplot(gs[0, 3])
    h1_f = summary[best_fru]["h1_independent_rgb"]
    h1_c = summary[best_cyl]["h1_independent_rgb"]
    wavelengths = np.array([640, 554, 495])  # Mastcam Bayer R, G, B effective nm
    obj_f = np.array(h1_f["albedo_obj_rgb"])
    soil_f = np.array(h1_f["albedo_soil_rgb"])
    obj_c = np.array(h1_c["albedo_obj_rgb"])
    ax_sp.plot(wavelengths, obj_f / obj_f[1], "o-", color="#1976d2", lw=2, label="Object (Frustum fit)")
    ax_sp.plot(wavelengths, obj_c / obj_c[1], "s--", color="#00acc1", lw=1.8, label="Object (Cylinder fit)")
    ax_sp.plot(wavelengths, soil_f / soil_f[1], "^-", color="#d84315", lw=2, label="Martian Regolith")
    ax_sp.set_xlabel("Mastcam Bayer Band (nm)")
    ax_sp.set_ylabel("Rel. radiance factor (norm. G=554 nm)")
    ax_sp.set_title(f"Object vs. Soil Spectrum\n(ΔAIC H0-H1 = +{summary[best_fru]['delta_aic_h0_minus_h1']:.0f})", fontsize=9.5, fontweight="bold")
    ax_sp.set_xticks([495, 554, 640])
    ax_sp.set_xticklabels(["B (495)", "G (554)", "R (640)"])
    ax_sp.grid(True, alpha=0.3)
    ax_sp.legend(fontsize=7.5)

    # Bottom row: Per-band signed residual maps for best frustum (R, G, B) + Skylight chromaticity
    for b_idx, b_name in enumerate(["Red (640 nm)", "Green (554 nm)", "Blue (495 nm)"]):
        ax = fig.add_subplot(gs[1, b_idx])
        resid_b = (pred_rgbs[best_fru][:, :, b_idx] - obs_rgb[:, :, b_idx]) * fit_mask
        im = ax.imshow(resid_b, cmap="RdBu_r", vmin=-0.03, vmax=0.03, extent=extent, interpolation="nearest")
        rms_b = h1_f["band_rms_rad"][b_idx]
        ax.set_title(f"{b_name} Residual\nRMS = {rms_b:.4f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    ax_sky = fig.add_subplot(gs[1, 3])
    sky_f = np.array(h1_f["sky_frac_rgb"])
    sky_c = np.array(h1_c["sky_frac_rgb"])
    x_b = np.arange(3)
    ax_sky.bar(x_b - 0.18, sky_f, width=0.34, color="#388e3c", label="Frustum fit")
    ax_sky.bar(x_b + 0.18, sky_c, width=0.34, color="#1976d2", label="Cylinder fit")
    ax_sky.set_xticks(x_b)
    ax_sky.set_xticklabels(["Red", "Green", "Blue"])
    ax_sky.set_ylabel("Diffuse Skylight Fraction $f_{\\mathrm{sky}}$")
    ax_sky.set_title("Martian Skylight Chromaticity\n(Shadow-to-Sun Ratio)", fontsize=9.5, fontweight="bold")
    ax_sky.grid(True, axis="y", alpha=0.3)
    ax_sky.legend(fontsize=7.5)

    fig.savefig(fig_dir / "rgb_spectral_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Saved RGB spectral figure to {fig_dir / 'rgb_spectral_comparison.png'}")
    return summary


if __name__ == "__main__":
    run_rgb_analysis(Path(__file__).resolve().parents[1] / "outputs")
