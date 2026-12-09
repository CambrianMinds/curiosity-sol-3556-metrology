"""Appendix B: Constant-diameter circular cylinder with a localized Gaussian soil collar.

Tests whether a localized regolith mound banking up against the lower flank of a
constant-diameter cylinder resolves the radiance-vs-far-arc split without physical taper,
and evaluates full-ROI DRXX radiance, closed-loop A/B/C/D metrology, zero-shape-refit
Mastcam-34 left-camera stereo projections, and a publication vector figure.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

import cahvor
import closed_loop_metrology as clm
import fit
import geometry
import io_pds
import masks
import photometry
import stereo_project as sp

INK = "#26343D"
ACCENT = "#216B75"
RULE = "#B8C5C8"


def intersect_regolith_with_collar(
    origins: np.ndarray,
    dirs: np.ndarray,
    regolith: geometry.RegolithSpec,
    collar_mx: float,
    collar_my: float,
    collar_amp: float,
    collar_sig: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic/Newton ray intersection with tilted plane + localized Gaussian soil collar."""
    n_rays = dirs.shape[0]
    g1, g2, gn = geometry.orthonormal_basis_from_axis(regolith.normal)

    rel_o = origins - regolith.anchor[None, :]
    ox = np.einsum("ij,j->i", rel_o, g1)
    oy = np.einsum("ij,j->i", rel_o, g2)
    oz = np.einsum("ij,j->i", rel_o, gn)
    if ox.shape[0] == 1 and n_rays > 1:
        ox = np.broadcast_to(ox, (n_rays,))
        oy = np.broadcast_to(oy, (n_rays,))
        oz = np.broadcast_to(oz, (n_rays,))

    dx = np.einsum("ij,j->i", dirs, g1)
    dy = np.einsum("ij,j->i", dirs, g2)
    dz = np.einsum("ij,j->i", dirs, gn)

    valid_p = np.abs(dz) > 1e-12
    t0 = np.where(valid_p, -oz / np.where(valid_p, dz, 1.0), geometry.INF)
    t = np.where(valid_p & (t0 > 1e-6), np.maximum(1e-5, t0 - collar_amp / np.maximum(np.abs(dz), 0.1)), geometry.INF)
    valid = valid_p & (t0 > 1e-6) & (t0 < 1e4)

    inv_s2 = 1.0 / (collar_sig * collar_sig)
    for _ in range(7):
        xh = ox + t * dx
        yh = oy + t * dy
        zh = oz + t * dz
        rx = xh - collar_mx
        ry = yh - collar_my
        g = collar_amp * np.exp(-0.5 * (rx * rx + ry * ry) * inv_s2)
        dgdx = -g * rx * inv_s2
        dgdy = -g * ry * inv_s2
        f = zh - g
        df = dz - (dgdx * dx + dgdy * dy)
        step = np.where(valid & (np.abs(df) > 1e-10), f / np.where(np.abs(df) > 1e-10, df, 1.0), 0.0)
        t = np.where(valid, t - np.clip(step, -0.02, 0.02), geometry.INF)

    t = np.where(valid & (t > 1e-6), t, geometry.INF)
    xh = ox + t * dx
    yh = oy + t * dy
    rx = xh - collar_mx
    ry = yh - collar_my
    g = collar_amp * np.exp(-0.5 * (rx * rx + ry * ry) * inv_s2)
    dgdx = -g * rx * inv_s2
    dgdy = -g * ry * inv_s2
    nx = -dgdx
    ny = -dgdy
    nz = np.ones_like(nx)
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_world = (
        (nx / nn)[:, None] * g1[None, :]
        + (ny / nn)[:, None] * g2[None, :]
        + (nz / nn)[:, None] * gn[None, :]
    )
    return t, normal_world


def render_with_collar(
    cam_origin: np.ndarray,
    rays_flat: np.ndarray,
    height: int,
    width: int,
    ss: int,
    sun_dir: np.ndarray,
    body: geometry.BodySpec,
    regolith: geometry.RegolithSpec,
    phot: photometry.PhotometrySpec,
    collar: Tuple[float, float, float, float],
) -> np.ndarray:
    """Render calibrated radiance image with localized Gaussian soil collar + PSF."""
    n_rays = rays_flat.shape[0]
    origins = cam_origin[None, :]
    mx, my, amp, sig = collar

    t_body, n_body, mat_body = geometry.intersect_body(origins, rays_flat, body)
    t_soil, n_soil = intersect_regolith_with_collar(origins, rays_flat, regolith, mx, my, amp, sig)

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
        t_sh_s, _ = intersect_regolith_with_collar(sh_origins, sh_dirs, regolith, mx, my, amp, sig)
        in_shadow[check_mask] = (t_sh_b < geometry.INF) | (t_sh_s < geometry.INF)

    sun_vis = np.where((n_dot_l > 0.0) & (~in_shadow), 1.0, 0.0)
    brdf_obj = photometry._brdf_factor(n_dot_l, n_dot_v, n_vis, view_dirs, sun_dir, phot)
    brdf_soil = np.maximum(n_dot_l, 0.0)

    up_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    sky_hemi = 0.5 * (1.0 + np.clip(np.einsum("ij,j->i", n_vis, up_vec), -1.0, 1.0))
    albedo = np.where(mat_vis == 10, phot.albedo_soil, phot.albedo_obj)
    direct = np.where(mat_vis == 10, brdf_soil, brdf_obj) * sun_vis
    radiance_sub = np.where(
        mat_vis > 0,
        albedo * (direct + phot.sky_frac * sky_hemi),
        phot.albedo_soil * phot.sky_frac,
    )
    rad_native_sharp = radiance_sub.reshape(height, ss, width, ss).mean(axis=(1, 3))
    if phot.psf_sigma_px > 1e-4:
        return gaussian_filter(rad_native_sharp, sigma=phot.psf_sigma_px, mode="nearest")
    return rad_native_sharp


def save_collar_figure(
    obs: np.ndarray,
    pred: np.ndarray,
    fit_mask: np.ndarray,
    stations: Dict[str, np.ndarray],
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    summary: Dict,
    fig_path: Path,
) -> None:
    """Export 3-panel vector PDF comparing Observed DRXX, Cylinder+Collar render, and signed residual."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.2,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]
    vmin, vmax = 0.0, float(np.percentile(obs, 99.5))
    resid = (pred - obs) * fit_mask

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(6.85, 2.25), constrained_layout=True)

    ax0.imshow(obs, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
    for fam, col in (("A", "#00e5ff"), ("B", "#ffea00"), ("C", "#76ff03"), ("D", "#ff5252")):
        pts = stations[fam]
        ax0.plot(pts[:, 0], pts[:, 1], ".", color=col, ms=1.6, alpha=0.9)
    ax0.set_title("Observed DRXX (A/B/C/D)", fontsize=8.3, fontweight="bold")

    ax1.imshow(pred, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
    ax1.set_title(
        f"Cylinder + Collar (R={summary['r_near_mm']:.2f} mm)\nRMS={summary['rms_rad']:.5f}, B_6anc={summary['closed_loop']['far_6anchor_test_rms_px']:.3f} px",
        fontsize=7.8,
        fontweight="bold",
    )
    ax1.text(
        x0 + 2,
        y1 - 3.5,
        f"Collar h={summary['collar_mm']['amp']:.2f} mm, σ={summary['collar_mm']['sig']:.2f} mm",
        color="#FFF59D",
        fontsize=6.4,
        bbox=dict(facecolor="black", alpha=0.58, pad=1.2, edgecolor="none"),
    )

    im2 = ax2.imshow(resid, cmap="RdBu_r", vmin=-0.03, vmax=0.03, extent=extent, interpolation="nearest")
    ax2.contour(
        np.arange(x0, x1),
        np.arange(y0, y1),
        fit_mask.astype(float),
        levels=[0.5],
        colors="#2E7D32",
        linewidths=0.55,
    )
    ax2.set_title(
        f"Signed Residual (Model − Obs)\nF1 r={summary['stereo']['F1_r']:.3f}, F2 r={summary['stereo']['F2_r']:.3f}",
        fontsize=7.8,
        fontweight="bold",
    )

    for ax in (ax0, ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im2, ax=ax2, shrink=0.88, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8)
    fig.savefig(fig_path)
    plt.close(fig)


def run_soil_collar(out_dir: Path, fig_dir: Path) -> Dict:
    t0 = time.perf_counter()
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
    obs_vec = crop["lum_rad"][fit_mask]
    n_px = int(obs_vec.size)
    h, w = crop["lum_rad"].shape
    init_pose = cahvor.compute_initial_cylinder_pose(cam, sun)

    base_param = fit.SceneParameterizer(kind="perp_cylinder", init_pose=init_pose, brdf="lommel_seeliger", use_berm=False)
    names = list(base_param.names) + ["collar_mx", "collar_my", "collar_amp", "collar_sig"]
    x0 = np.concatenate([base_param.x0, [0.004, 0.008, 0.005, 0.009]])
    lb = np.concatenate([base_param.lb, [-0.025, -0.025, 0.000, 0.003]])
    ub = np.concatenate([base_param.ub, [0.025, 0.025, 0.018, 0.025]])
    k = len(names)
    span = ub - lb
    u0 = np.clip((x0 - lb) / span, 1e-6, 1.0 - 1e-6)

    rays_c, _, _ = cahvor.build_supersampled_rays(crop["x0"], crop["x1"], crop["y0"], crop["y1"], cam, ss=3)
    rays_f, _, _ = cahvor.build_supersampled_rays(crop["x0"], crop["x1"], crop["y0"], crop["y1"], cam, ss=4)
    rays_e, _, _ = cahvor.build_supersampled_rays(crop["x0"], crop["x1"], crop["y0"], crop["y1"], cam, ss=6)

    def unpack_all(u: np.ndarray):
        x = lb + u * span
        body, reg, phot = base_param.unpack(x[:-4])
        collar = tuple(float(v) for v in x[-4:])
        return body, reg, phot, collar

    def make_res(rays: np.ndarray, ss: int):
        def _r(u: np.ndarray) -> np.ndarray:
            body, reg, phot, collar = unpack_all(u)
            pred = render_with_collar(cam["C"], rays, h, w, ss, sun, body, reg, phot, collar)
            px_res = (pred[fit_mask] - obs_vec) / noise_sigma
            rear_top_z = fit.rear_top_height_above_soil(body, reg)
            pen = max(0.0, (0.00030 - rear_top_z) / 0.00020) * 10.0
            return np.append(px_res, pen)
        return _r

    res1 = least_squares(make_res(rays_c, 3), u0, bounds=(0.0, 1.0), method="trf", diff_step=0.015, max_nfev=70, ftol=1e-4, xtol=1e-4)
    res2 = least_squares(make_res(rays_f, 4), res1.x, bounds=(0.0, 1.0), method="trf", diff_step=0.005, max_nfev=45, ftol=1e-5, xtol=1e-5)

    body, reg, phot, collar = unpack_all(res2.x)
    pred = render_with_collar(cam["C"], rays_e, h, w, 6, sun, body, reg, phot, collar)
    diff = pred[fit_mask] - obs_vec
    rms = float(np.sqrt(np.mean(diff * diff)))
    chi2 = float(np.sum((diff / noise_sigma) ** 2))
    chi2_red = chi2 / (n_px - k)
    aic = chi2 + 2.0 * k
    corr_area = fit.psf_correlation_area_px(fit.INSTRUMENT_PSF_SIGMA_PX)
    aic_eff = chi2 / corr_area + 2.0 * k

    m = clm.evaluate_image_metrology(pred, crop["x0"], crop["y0"])
    cl_clean = {kk: vv for kk, vv in m.items() if not kk.startswith("pts_")}

    locked_shifts = [(-0.75, +2.25), (+0.50, +2.50)]
    st_r, st_rms = [], []
    for pair, lshift in zip(stereo_meta["pairs"], locked_shifts):
        prod = pair["product"]
        cam_l = {kk: np.asarray(vv, dtype=np.float64) if isinstance(vv, list) else vv for kk, vv in pair["camera"].items()}
        u_c, v_c = cahvor.cahvor_project_3d(init_pose["p_near"], cam_l)
        cx, cy = int(round(float(u_c))), int(round(float(v_c)))
        x0_l, x1_l, y0_l, y1_l = cx - 22, cx + 22, cy - 20, cy + 20
        obs_rgb_l, obs_l = sp.load_left_crop(prod, x0_l, x1_l, y0_l, y1_l, int(cam_l["width"]), int(cam_l["height"]))
        valid_l = np.all(obs_rgb_l > 0.0, axis=2)
        rays_l, _, _ = cahvor.build_supersampled_rays(x0_l, x1_l, y0_l, y1_l, cam_l, ss=6)
        phot_l = photometry.PhotometrySpec(
            albedo_obj=phot.albedo_obj, albedo_soil=phot.albedo_soil,
            sky_frac=phot.sky_frac, brdf=phot.brdf, roughness=phot.roughness, psf_sigma_px=0.65,
        )
        pred_l = render_with_collar(cam_l["C"], rays_l, y1_l - y0_l, x1_l - x0_l, 6, sun, body, reg, phot_l, collar)
        st = sp.best_subpixel_correlation(obs_l, pred_l, valid_mask=valid_l, fixed_shift=lshift)
        st_r.append(st["r_fixed_shift"])
        st_rms.append(st["rms_fixed_shift"])

    x_opt = lb + res2.x * span
    hits = [n for n, v, lo, hi in zip(names, x_opt, lb, ub) if (v - lo) < 1e-4 * (hi - lo) or (hi - v) < 1e-4 * (hi - lo)]

    flat_cyl = fit_results["perp_cylinder_flat_lommel"]
    flat_fru = fit_results["perp_frustum_flat_lommel"]
    berm_fru = fit_results["perp_frustum_berm_lommel"]

    summary = {
        "model": "perp_cylinder_collar_lommel",
        "k": k,
        "n_px": n_px,
        "r_near_mm": float(body.r_near * 1e3),
        "r_far_mm": float(body.r_near * 1e3),
        "length_mm": float(body.length * 1e3),
        "collar_mm": {
            "mx": float(collar[0] * 1e3),
            "my": float(collar[1] * 1e3),
            "amp": float(collar[2] * 1e3),
            "sig": float(collar[3] * 1e3),
        },
        "rms_rad": rms,
        "chi2": chi2,
        "chi2_red": chi2_red,
        "aic": aic,
        "aic_eff": aic_eff,
        "delta_aic_vs_flat_cylinder": float(aic - flat_cyl["aic"]),
        "delta_aic_eff_vs_flat_cylinder": float(aic_eff - flat_cyl["aic_eff"]),
        "delta_aic_vs_flat_frustum": float(aic - flat_fru["aic"]),
        "delta_aic_eff_vs_flat_frustum": float(aic_eff - flat_fru["aic_eff"]),
        "delta_aic_eff_vs_berm_frustum": float(aic_eff - berm_fru["aic_eff"]),
        "bound_hits": hits,
        "closed_loop": cl_clean,
        "stereo": {
            "F1_r": float(st_r[0]),
            "F1_rms": float(st_rms[0]),
            "F2_r": float(st_r[1]),
            "F2_rms": float(st_rms[1]),
        },
        "elapsed_s": float(time.perf_counter() - t0),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "soil_collar_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_collar_figure(
        crop["lum_rad"], pred, fit_mask, stations,
        crop["x0"], crop["x1"], crop["y0"], crop["y1"],
        summary, fig_dir / "soil-collar.pdf",
    )
    print(f"Saved soil_collar_results.json and soil-collar.pdf (RMS={rms:.5f}, F1 r={st_r[0]:.3f}, F2 r={st_r[1]:.3f})")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_soil_collar(root / "outputs", root / "paper-figures")
