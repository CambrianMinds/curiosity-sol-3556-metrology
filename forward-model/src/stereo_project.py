"""Independent Mastcam-34 left-camera stereo forward projection & verification.

Projects the right-camera (Mastcam-100) best-fit 3D forward models directly into both
independent Mastcam-34 left-camera stereo frames (3556ML1025170721006376C00 and
3556ML1025170731006377C00) with ZERO shape refitting, renders synthetic left-camera
calibrated radiance images via exact left-camera CAHVOR raycasting, and scores them
against the real PDS left-camera images.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import shift as nd_shift

import cahvor
import fit
import io_pds
import photometry

ML_RAD_SCALE_RGB = np.array([1.284e-04, 1.189e-04, 1.109e-04], dtype=np.float64)


def load_left_crop(
    product: str, x0: int, x1: int, y0: int, y1: int, width: int = 1152, height: int = 432
) -> Tuple[np.ndarray, np.ndarray]:
    """Load calibrated Mastcam-34 left-camera crop (rad_rgb, lum_rad).

    Reads from SOL3556_STEREO_DIR when configured, otherwise uses bundled calibrated_crops.npz.
    """
    env_dir = os.environ.get("SOL3556_STEREO_DIR")
    if env_dir:
        for suffix in ("_DRXX.IMG", "_DRXX.IMG.response"):
            cand = Path(env_dir) / f"{product}{suffix}"
            if cand.is_file():
                raw = np.fromfile(cand, dtype=">u2").reshape((3, height, width))
                dn_rgb = np.transpose(raw, (1, 2, 0)).astype(np.float64)
                rad_rgb = dn_rgb * ML_RAD_SCALE_RGB[None, None, :]
                lum_rad = rad_rgb.mean(axis=2)
                return rad_rgb[y0:y1, x0:x1, :].copy(), lum_rad[y0:y1, x0:x1].copy()

    z = np.load(io_pds.BUNDLED_CROPS_PATH)
    bx0, bx1, by0, by1 = [int(v) for v in z[f"{product}_bounds"]]
    if (x0, x1, y0, y1) != (bx0, bx1, by0, by1):
        raise ValueError(
            f"Requested stereo crop [{x0}:{x1}, {y0}:{y1}] != bundled [{bx0}:{bx1}, {by0}:{by1}]."
        )
    return z[f"{product}_rad_rgb"].copy(), z[f"{product}_lum_rad"].copy()


def best_subpixel_correlation(
    obs: np.ndarray,
    pred: np.ndarray,
    valid_mask: np.ndarray | None = None,
    fixed_shift: Tuple[float, float] | None = None,
    max_shift: float = 5.0,
) -> Dict[str, float]:
    """Evaluate zero-shift, frame-locked boresight-shift, and best sub-pixel shift Pearson r and RMS."""
    sl = slice(6, -6)
    vm = np.ones_like(obs[sl, sl], dtype=bool) if valid_mask is None else valid_mask[sl, sl]

    def corr_and_rms(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
        av = a[vm]
        bv = b[vm]
        a0 = av - av.mean()
        b0 = bv - bv.mean()
        denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
        r_val = float(np.sum(a0 * b0) / denom) if denom > 1e-12 else 0.0
        rms_val = float(np.sqrt(np.mean((bv - av) ** 2)))
        return r_val, rms_val

    r_zero, rms_zero = corr_and_rms(obs[sl, sl], pred[sl, sl])

    best_r = r_zero
    best_du, best_dv = 0.0, 0.0
    grid = np.linspace(-max_shift, max_shift, 41)  # 0.25 px step
    for dv in grid:
        for du in grid:
            shifted = nd_shift(pred, shift=(dv, du), order=1, mode="nearest")
            r, _ = corr_and_rms(obs[sl, sl], shifted[sl, sl])
            if r > best_r:
                best_r = r
                best_du, best_dv = float(du), float(dv)

    shifted_best = nd_shift(pred, shift=(best_dv, best_du), order=1, mode="nearest")
    _, rms_best = corr_and_rms(obs[sl, sl], shifted_best[sl, sl])

    if fixed_shift is not None:
        f_du, f_dv = fixed_shift
        shifted_fixed = nd_shift(pred, shift=(f_dv, f_du), order=1, mode="nearest")
        r_fixed, rms_fixed = corr_and_rms(obs[sl, sl], shifted_fixed[sl, sl])
    else:
        f_du, f_dv = best_du, best_dv
        r_fixed, rms_fixed = best_r, rms_best

    return {
        "n_valid_interior_px": int(vm.sum()),
        "r_zero_shift": r_zero,
        "rms_zero_shift": rms_zero,
        "fixed_du_px": float(f_du),
        "fixed_dv_px": float(f_dv),
        "r_fixed_shift": r_fixed,
        "rms_fixed_shift": rms_fixed,
        "best_du_px": best_du,
        "best_dv_px": best_dv,
        "r_aligned": best_r,
        "rms_aligned": rms_best,
    }


def run_stereo_projection(out_dir: Path) -> Dict:
    fit_results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    stereo_meta = json.loads((io_pds.CURIOSITY_DIR / "sources" / "stereo-check.json").read_text(encoding="utf-8"))
    geom_right = io_pds.load_camera_geometry()
    sun = geom_right["sun_dir"]
    init_pose = cahvor.compute_initial_cylinder_pose(geom_right["camera"], sun)

    models_to_project = [
        ("perp_frustum_berm_lommel", "Frustum (Berm, LS)"),
        ("perp_frustum_flat_lommel", "Frustum (Flat, LS)"),
        ("perp_cylinder_flat_lommel", "Cylinder (Flat, LS)"),
        ("oblique_cylinder_flat_lommel", "Oblique Cyl (Flat, LS)"),
        ("ellipsoid_flat_lommel", "Ellipsoid Control"),
    ]

    summary: Dict[str, Dict] = {}
    fig_panels = []

    for pair in stereo_meta["pairs"]:
        prod = pair["product"]
        cam_l = {k: np.asarray(v, dtype=np.float64) if isinstance(v, list) else v for k, v in pair["camera"].items()}
        # Project the nominal 3D object center into the left frame to define a 44x40 Mastcam-34 crop
        u_c, v_c = cahvor.cahvor_project_3d(init_pose["p_near"], cam_l)
        cx, cy = int(round(float(u_c))), int(round(float(v_c)))
        hw, hh = 22, 20
        x0, x1 = cx - hw, cx + hw
        y0, y1 = cy - hh, cy + hh
        obs_rgb_crop, obs_crop = load_left_crop(prod, x0, x1, y0, y1, int(cam_l["width"]), int(cam_l["height"]))
        valid_left_mask = np.all(obs_rgb_crop > 0.0, axis=2)

        ss = 6
        rays_l, _, _ = cahvor.build_supersampled_rays(x0, x1, y0, y1, cam_l, ss=ss)

        print(f"\n=== Left Stereo Frame: {prod} (baseline={pair['baseline_m']:.4f} m, center=({float(u_c):.2f}, {float(v_c):.2f}) px) ===")
        print(f"{'Model':30s} | {'r(0-sh)':>7s} | {'RMS(0-sh)':>9s} | {'r(lock)':>7s} | {'r(algn)':>7s} | {'RMS(algn)':>9s} | {'shift (du, dv) px'}")
        print("-" * 102)

        pair_res = {
            "product": prod,
            "baseline_m": float(pair["baseline_m"]),
            "projected_near_center_px": [float(u_c), float(v_c)],
            "crop_bounds": [x0, x1, y0, y1],
            "models": {},
        }
        renders_pair = {}
        raw_preds = {}

        for key, title in models_to_project:
            if key not in fit_results:
                continue
            r = fit_results[key]
            param = fit.SceneParameterizer(
                kind=r["kind"], init_pose=init_pose, brdf=r["brdf"], use_berm=r["use_berm"]
            )
            body, reg, phot = param.unpack(np.asarray(r["x_opt"], dtype=np.float64))
            # Mastcam-34 PSF in native Mastcam-34 pixels (~0.65 px)
            phot_l = photometry.PhotometrySpec(
                albedo_obj=phot.albedo_obj,
                albedo_soil=phot.albedo_soil,
                sky_frac=phot.sky_frac,
                brdf=phot.brdf,
                roughness=phot.roughness,
                spec_weight=phot.spec_weight,
                spec_power=phot.spec_power,
                psf_sigma_px=0.65,
            )
            pred_l = photometry.render_forward_image(
                cam_l["C"], rays_l, y1 - y0, x1 - x0, ss, sun, body, reg, phot_l
            )["radiance"]
            raw_preds[key] = pred_l
            stats_pre = best_subpixel_correlation(obs_crop, pred_l, valid_mask=valid_left_mask)
            pair_res["models"][key] = stats_pre

        # Frame-locked camera-pointing shift (median across rotational-solid models for this stereo pair)
        rot_keys = [k for k, _ in models_to_project if "ellipsoid" not in k and k in pair_res["models"]]
        lock_du = float(np.median([pair_res["models"][k]["best_du_px"] for k in rot_keys]))
        lock_dv = float(np.median([pair_res["models"][k]["best_dv_px"] for k in rot_keys]))
        pair_res["locked_boresight_shift_px"] = [lock_du, lock_dv]

        for key, title in models_to_project:
            if key not in raw_preds:
                continue
            pred_l = raw_preds[key]
            stats = best_subpixel_correlation(
                obs_crop, pred_l, valid_mask=valid_left_mask, fixed_shift=(lock_du, lock_dv)
            )
            pair_res["models"][key] = stats
            renders_pair[key] = nd_shift(
                pred_l, shift=(stats["best_dv_px"], stats["best_du_px"]), order=1, mode="nearest"
            )
            print(
                f"{key:30s} | {stats['r_zero_shift']:7.3f} | {stats['rms_zero_shift']:9.5f} | "
                f"{stats['r_fixed_shift']:7.3f} | {stats['r_aligned']:7.3f} | {stats['rms_aligned']:9.5f} | "
                f"({stats['best_du_px']:+5.2f}, {stats['best_dv_px']:+5.2f})"
            )

        summary[prod] = pair_res
        fig_panels.append((prod, obs_crop, renders_pair, pair_res))

    (out_dir / "stereo_projection_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate Stereo Forward Projection Figure (2 rows x 4 cols: Obs, Frustum, Cylinder, Ellipsoid)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4), constrained_layout=True)

    show_keys = [
        ("perp_frustum_flat_lommel", "Frustum (Flat, LS)"),
        ("perp_cylinder_flat_lommel", "Cylinder (Flat, LS)"),
        ("ellipsoid_flat_lommel", "Ellipsoid Control"),
    ]
    for row, (prod, obs_crop, renders_pair, pair_res) in enumerate(fig_panels):
        x0, x1, y0, y1 = pair_res["crop_bounds"]
        extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]
        vmin, vmax = 0.0, float(np.percentile(obs_crop, 99.5))

        ax0 = axes[row, 0]
        ax0.imshow(obs_crop, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        ax0.set_title(f"Observed Mastcam-34\n{prod[-11:]}", fontsize=9.5, fontweight="bold")
        ax0.set_ylabel(f"Frame {row+1} (B={pair_res['baseline_m']:.3f} m)", fontsize=9, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        for col, (key, title) in enumerate(show_keys, start=1):
            ax = axes[row, col]
            pred = renders_pair[key]
            st = pair_res["models"][key]
            ax.imshow(pred, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
            ax.set_title(
                f"{title}\nr={st['r_aligned']:.3f}, RMS={st['rms_aligned']:.4f}\n(0-sh: r={st['r_zero_shift']:.3f}, RMS={st['rms_zero_shift']:.4f})",
                fontsize=8.3,
            )
            ax.set_xticks([]); ax.set_yticks([])

    fig.savefig(fig_dir / "stereo_left_forward_projection.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved stereo projection figure to {fig_dir / 'stereo_left_forward_projection.png'}")
    return summary


if __name__ == "__main__":
    run_stereo_projection(Path(__file__).resolve().parents[1] / "outputs")
