"""Nonlinear inverse fitting and model selection for the Curiosity Sol 3556 forward model."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

import cahvor
import geometry
import io_pds
import masks
import photometry


class SceneParameterizer:
    """Maps a flat parameter vector to (BodySpec, RegolithSpec, PhotometrySpec)."""

    def __init__(
        self,
        kind: str,
        init_pose: Dict[str, np.ndarray | float],
        brdf: str = "lambert",
        use_berm: bool = False,
        free_cap_albedo: bool = False,
    ) -> None:
        self.kind = kind
        self.brdf = brdf
        self.use_berm = use_berm
        self.free_cap_albedo = free_cap_albedo

        self.p_near0 = np.asarray(init_pose["p_near"], dtype=np.float64)
        self.e_u = np.asarray(init_pose["e_u"], dtype=np.float64)
        self.e_v = np.asarray(init_pose["e_v"], dtype=np.float64)
        self.a1, self.a2, self.axis0 = geometry.orthonormal_basis_from_axis(
            np.asarray(init_pose["axis_far_away"], dtype=np.float64)
        )

        # Build parameter names, initial values, and bounds
        names: List[str] = []
        x0: List[float] = []
        lb: List[float] = []
        ub: List[float] = []

        def add(name: str, val: float, lo: float, hi: float) -> None:
            names.append(name)
            x0.append(float(val))
            lb.append(float(lo))
            ub.append(float(hi))

        # Core body geometry (6)
        add("du_m", 0.0, -0.004, 0.004)
        add("dv_m", 0.0, -0.004, 0.004)
        add("ax_t1", 0.0, -0.7, 0.7)
        add("ax_t2", 0.0, -0.7, 0.7)
        add("r_near", float(init_pose["radius_m"]), 0.0038, 0.0080)
        add("length", float(init_pose["length_m"]), 0.0120, 0.0260)

        # Model-specific geometry
        if kind == "perp_frustum":
            add("r_far", float(init_pose["radius_m"]) * 0.92, 0.0015, 0.0085)
        elif kind == "oblique_cylinder":
            add("front_tx", 0.0, -0.8, 0.8)
            add("front_ty", 0.0, -0.8, 0.8)
            add("rear_tx", 0.0, -0.8, 0.8)
            add("rear_ty", 0.0, -0.8, 0.8)
        elif kind == "hollow_cylinder":
            add("wall_thickness", 0.0010, 0.0002, 0.0035)
            add("cavity_depth", 0.0140, 0.0020, 0.0280)
        elif kind == "ellipsoid":
            add("ellip_ry", float(init_pose["radius_m"]), 0.0025, 0.0090)

        # Regolith surface (3 for flat tilted plane, +3 for quadratic berm)
        add("soil_h", -0.0045, -0.014, 0.008)
        add("soil_tx", 0.0, -1.2, 1.2)
        add("soil_ty", 0.0, -1.2, 1.2)
        if use_berm:
            add("c_x2", 0.0, -25.0, 25.0)
            add("c_y2", 0.0, -25.0, 25.0)
            add("c_xy", 0.0, -25.0, 25.0)

        # Photometry & PSF (4 base)
        add("albedo_obj", 0.115, 0.05, 0.28)
        add("albedo_soil", 0.055, 0.02, 0.15)
        add("sky_frac", 0.16, 0.02, 0.55)
        add("psf_sigma_px", 0.80, 0.30, 1.80)

        if free_cap_albedo:
            add("albedo_cap", 0.115, 0.01, 0.25)

        if brdf in ("lommel_seeliger", "oren_nayar"):
            add("roughness", 0.35, 0.0, 1.0)
        elif brdf == "diffuse_specular":
            add("spec_weight", 0.10, 0.0, 1.0)
            add("spec_power", 16.0, 2.0, 80.0)

        self.names = names
        self.x0 = np.asarray(x0, dtype=np.float64)
        self.lb = np.asarray(lb, dtype=np.float64)
        self.ub = np.asarray(ub, dtype=np.float64)

    def unpack(self, x: np.ndarray) -> Tuple[geometry.BodySpec, geometry.RegolithSpec, photometry.PhotometrySpec]:
        p = {name: float(val) for name, val in zip(self.names, x)}
        p_near = self.p_near0 + p["du_m"] * self.e_u + p["dv_m"] * self.e_v
        axis = self.axis0 + p["ax_t1"] * self.a1 + p["ax_t2"] * self.a2
        axis /= np.linalg.norm(axis)

        body = geometry.BodySpec(
            kind=self.kind,
            p_near=p_near,
            axis=axis,
            r_near=p["r_near"],
            length=p["length"],
            r_far=p.get("r_far"),
            front_tx=p.get("front_tx", 0.0),
            front_ty=p.get("front_ty", 0.0),
            rear_tx=p.get("rear_tx", 0.0),
            rear_ty=p.get("rear_ty", 0.0),
            wall_thickness=p.get("wall_thickness", 0.001),
            cavity_depth=p.get("cavity_depth", 0.014),
            ellip_ry=p.get("ellip_ry"),
        )

        # Regolith normal anchored relative to rover-up [0, 0, -1]
        up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        n_soil = np.array([p["soil_tx"], p["soil_ty"], -1.0], dtype=np.float64)
        n_soil /= np.linalg.norm(n_soil)
        anchor = p_near + p["soil_h"] * up
        regolith = geometry.RegolithSpec(
            anchor=anchor,
            normal=n_soil,
            c_x2=p.get("c_x2", 0.0),
            c_y2=p.get("c_y2", 0.0),
            c_xy=p.get("c_xy", 0.0),
        )

        phot = photometry.PhotometrySpec(
            albedo_obj=p["albedo_obj"],
            albedo_soil=p["albedo_soil"],
            albedo_cap=p.get("albedo_cap"),
            sky_frac=p["sky_frac"],
            brdf=self.brdf,
            roughness=p.get("roughness", 0.35),
            spec_weight=p.get("spec_weight", 0.0),
            spec_power=p.get("spec_power", 16.0),
            psf_sigma_px=p["psf_sigma_px"],
        )
        return body, regolith, phot


def fit_single_model(
    target_lum: np.ndarray,
    fit_mask: np.ndarray,
    cam: Dict[str, np.ndarray],
    sun_dir: np.ndarray,
    crop_bounds: Tuple[int, int, int, int],
    param: SceneParameterizer,
    noise_sigma: float = 0.00778238,
    ss_opt: int = 3,
    ss_eval: int = 6,
    max_nfev: int = 80,
    x_init: Optional[np.ndarray] = None,
    loss: str = "linear",
) -> Dict:
    """Fit a single parametric 3D model to target_lum on fit_mask via 2-stage coarse-to-fine TRF."""
    x0_c, x1_c, y0_c, y1_c = crop_bounds
    h, w = target_lum.shape

    rays_coarse, _, _ = cahvor.build_supersampled_rays(x0_c, x1_c, y0_c, y1_c, cam, ss=ss_opt)
    ss_fine = max(ss_opt + 1, 4)
    rays_fine, _, _ = cahvor.build_supersampled_rays(x0_c, x1_c, y0_c, y1_c, cam, ss=ss_fine)
    rays_eval, _, _ = cahvor.build_supersampled_rays(x0_c, x1_c, y0_c, y1_c, cam, ss=ss_eval)

    obs_vec = target_lum[fit_mask]
    n_px = int(obs_vec.size)
    k = len(param.names)

    # Optimize in normalized [0, 1] box so finite-difference steps are uniformly well-conditioned
    # regardless of whether physical units are meters (~5e-3) or angles (~0.0).
    span = param.ub - param.lb
    start_x = param.x0.copy() if x_init is None else np.clip(x_init, param.lb + 1e-9, param.ub - 1e-9)
    u0 = np.clip((start_x - param.lb) / span, 1e-6, 1.0 - 1e-6)

    def u_to_x(u: np.ndarray) -> np.ndarray:
        return param.lb + u * span

    def make_residuals(rays: np.ndarray, ss: int):
        def _res(u: np.ndarray) -> np.ndarray:
            body, reg, phot = param.unpack(u_to_x(u))
            rendered = photometry.render_forward_image(
                cam["C"], rays, h, w, ss, sun_dir, body, reg, phot, return_aux=False
            )["radiance"]
            px_res = (rendered[fit_mask] - obs_vec) / noise_sigma
            # Enforce that the upper arc of the rear terminus remains visibly exposed
            # above the regolith plane (>= 0.30 mm ~ 1 px) to prevent zero-gradient underground drift.
            r_end = body.r_far if (body.kind == "perp_frustum" and body.r_far is not None) else body.r_near
            p_far = body.p_near + body.length * body.axis
            rear_top_z = float(np.dot(p_far - reg.anchor, reg.normal)) + float(r_end)
            min_exposure_m = 0.00030
            pen = max(0.0, (min_exposure_m - rear_top_z) / 0.00020) * 10.0
            return np.append(px_res, pen)

        return _res

    t0 = time.perf_counter()
    # Stage 1: Coarse step (1.5% of span) bridges ray-grid quantization cleanly
    res1 = least_squares(
        make_residuals(rays_coarse, ss_opt),
        u0,
        bounds=(0.0, 1.0),
        method="trf",
        loss=loss,
        diff_step=0.015,
        max_nfev=max_nfev,
        ftol=1e-4,
        xtol=1e-4,
    )
    # Stage 2: Finer supersampling & 0.5% step for sub-pixel polish
    res = least_squares(
        make_residuals(rays_fine, ss_fine),
        res1.x,
        bounds=(0.0, 1.0),
        method="trf",
        loss=loss,
        diff_step=0.005,
        max_nfev=max(30, max_nfev // 2),
        ftol=1e-5,
        xtol=1e-5,
    )
    elapsed = time.perf_counter() - t0
    total_nfev = int(res1.nfev + res.nfev)
    x_opt = u_to_x(res.x)

    # High-resolution final evaluation at ss_eval
    body, reg, phot = param.unpack(x_opt)
    eval_out = photometry.render_forward_image(
        cam["C"], rays_eval, h, w, ss_eval, sun_dir, body, reg, phot, return_aux=True
    )
    rad_pred = eval_out["radiance"]
    diff = rad_pred[fit_mask] - obs_vec
    rms_rad = float(np.sqrt(np.mean(diff * diff)))
    mae_rad = float(np.mean(np.abs(diff)))
    chi2 = float(np.sum((diff / noise_sigma) ** 2))
    dof = max(1, n_px - k)
    chi2_red = chi2 / dof
    aic = chi2 + 2.0 * k
    bic = chi2 + k * float(np.log(n_px))

    # Bound hit check
    bound_hits = [
        name
        for name, val, lo, hi in zip(param.names, x_opt, param.lb, param.ub)
        if (val - lo) < 1e-4 * (hi - lo) or (hi - val) < 1e-4 * (hi - lo)
    ]

    return {
        "kind": param.kind,
        "brdf": param.brdf,
        "use_berm": param.use_berm,
        "free_cap_albedo": param.free_cap_albedo,
        "k": k,
        "n_px": n_px,
        "dof": dof,
        "rms_rad": rms_rad,
        "mae_rad": mae_rad,
        "chi2": chi2,
        "chi2_red": chi2_red,
        "aic": aic,
        "bic": bic,
        "elapsed_s": elapsed,
        "nfev": total_nfev,
        "status": int(res.status),
        "bound_hits": bound_hits,
        "params": {name: float(val) for name, val in zip(param.names, x_opt)},
        "x_opt": x_opt.tolist(),
        "body_dict": {
            "kind": body.kind,
            "p_near": body.p_near.tolist(),
            "axis": body.axis.tolist(),
            "r_near_mm": body.r_near * 1e3,
            "r_far_mm": (body.r_far if body.r_far is not None else body.r_near) * 1e3,
            "length_mm": body.length * 1e3,
            "rear_top_above_soil_mm": (
                float(np.dot(body.p_near + body.length * body.axis - reg.anchor, reg.normal))
                + float(body.r_far if (body.kind == "perp_frustum" and body.r_far is not None) else body.r_near)
            ) * 1e3,
        },
        "regolith_dict": {
            "anchor": reg.anchor.tolist(),
            "normal": reg.normal.tolist(),
            "tilt_deg": float(np.degrees(np.arccos(np.clip(-reg.normal[2], -1.0, 1.0)))),
            "c_x2": reg.c_x2,
            "c_y2": reg.c_y2,
            "c_xy": reg.c_xy,
        },
        "photometry_dict": asdict(phot),
        "rendered": rad_pred,
        "aux": eval_out,
    }


def run_suite(output_dir: Path) -> Dict:
    """Run the full comparative 3D forward-modeling suite against calibrated DRXX radiance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crop = io_pds.load_drxx_crop()
    geom = io_pds.load_camera_geometry()
    rad_meta = io_pds.load_step3_radiometry()
    stations = io_pds.load_boundary_stations()

    cam = geom["camera"]
    sun = geom["sun_dir"]
    noise_sigma = float(rad_meta["soil_background_highfreq_noise_std_rad"])
    mask_dict = masks.build_fit_mask(crop["u"], crop["v"], crop["lum_rad"], stations)
    fit_mask = mask_dict["fit_mask"]
    crop_bounds = (crop["x0"], crop["x1"], crop["y0"], crop["y1"])
    init_pose = cahvor.compute_initial_cylinder_pose(cam, sun)

    configs = [
        ("perp_cylinder_flat_lambert", "perp_cylinder", "lambert", False),
        ("perp_cylinder_flat_lommel", "perp_cylinder", "lommel_seeliger", False),
        ("perp_cylinder_flat_oren", "perp_cylinder", "oren_nayar", False),
        ("perp_cylinder_flat_spec", "perp_cylinder", "diffuse_specular", False),
        ("perp_frustum_flat_lommel", "perp_frustum", "lommel_seeliger", False),
        ("oblique_cylinder_flat_lommel", "oblique_cylinder", "lommel_seeliger", False),
        ("hollow_cylinder_flat_lommel", "hollow_cylinder", "lommel_seeliger", False),
        ("perp_cylinder_berm_lommel", "perp_cylinder", "lommel_seeliger", True),
        ("perp_frustum_berm_lommel", "perp_frustum", "lommel_seeliger", True),
        ("ellipsoid_flat_lommel", "ellipsoid", "lommel_seeliger", False),
    ]

    results: Dict[str, Dict] = {}
    renders: Dict[str, np.ndarray] = {}

    print(
        f"Fitting {len(configs)} forward models on {int(fit_mask.sum())} DRXX pixels (noise_sigma={noise_sigma:.5f})...",
        flush=True,
    )
    for label, kind, brdf, use_berm in configs:
        param = SceneParameterizer(kind=kind, init_pose=init_pose, brdf=brdf, use_berm=use_berm)
        res = fit_single_model(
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
        )
        renders[label] = res.pop("rendered")
        res.pop("aux")
        results[label] = res
        b = res["body_dict"]
        print(
            f"  {label:32s} | k={res['k']:2d} | RMS={res['rms_rad']:.5f} | "
            f"chi2_red={res['chi2_red']:5.2f} | AIC={res['aic']:8.1f} | "
            f"R={b['r_near_mm']:.2f}->{b['r_far_mm']:.2f} mm, L={b['length_mm']:.1f} mm | "
            f"t={res['elapsed_s']:.1f}s | hits={res['bound_hits']}",
            flush=True,
        )

    # Save JSON summary and numpy renders
    (output_dir / "fit_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        output_dir / "renders.npz",
        observed=crop["lum_rad"],
        fit_mask=fit_mask,
        roi_mask=mask_dict["roi_mask"],
        pebble_mask=mask_dict["pebble_mask"],
        **renders,
    )
    return results


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    run_suite(out_dir)
