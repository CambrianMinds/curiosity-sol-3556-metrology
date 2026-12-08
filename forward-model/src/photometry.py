"""Martian surface photometry, shadow raycasting, and Mastcam-100 PSF forward renderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter

from geometry import BodySpec, INF, RegolithSpec, intersect_body, intersect_regolith


@dataclass
class PhotometrySpec:
    """Physical radiometric and optical PSF parameters (in DRXX calibrated radiance units).

    Note: `albedo_obj`, `albedo_soil`, and `albedo_cap` represent calibrated normal-incidence
    radiance factors rho = (F_sun / pi) * r_F in W m^-2 sr^-1 nm^-1 (not dimensionless I/F).
    In DRXX, object bright mean ~ 0.0985, shadow core ~ 0.0136, sunlit soil ~ 0.045-0.060.
    """

    albedo_obj: float = 0.115
    albedo_soil: float = 0.055
    albedo_cap: Optional[float] = None  # optional distinct radiance factor for near cap (defaults to albedo_obj)
    sky_frac: float = 0.14  # diffuse Martian skylight fraction relative to direct sun
    brdf: str = "lambert"  # "lambert", "lommel_seeliger", "oren_nayar", "diffuse_specular"
    # BRDF extra parameters
    roughness: float = 0.35  # Oren-Nayar sigma (rad) or Lommel-Seeliger mix [0..1]
    spec_weight: float = 0.0  # specular lobe weight (for "diffuse_specular")
    spec_power: float = 16.0  # Blinn-Phong exponent
    # Optical PSF & background
    psf_sigma_px: float = 0.80  # Mastcam-100 PSF sigma in native pixels
    cavity_ao: float = 0.45  # sky ambient-occlusion attenuation inside hollow cavity


def _brdf_factor(
    n_dot_l: np.ndarray,
    n_dot_v: np.ndarray,
    normals: np.ndarray,
    view_dirs: np.ndarray,
    sun_dir: np.ndarray,
    phot: PhotometrySpec,
) -> np.ndarray:
    """Evaluate directional reflectance factor (normalized so flat normal-incidence = 1)."""
    mu0 = np.maximum(n_dot_l, 0.0)
    mu = np.maximum(n_dot_v, 1e-4)

    if phot.brdf == "lambert":
        return mu0

    if phot.brdf == "lommel_seeliger":
        # Mix between Lambertian and Lommel-Seeliger (classic planetary regolith/dusty surface)
        # LS factor normalized to 1 at mu0=mu=1: 2 * mu0 / (mu0 + mu)
        w = np.clip(phot.roughness, 0.0, 1.0)
        ls = 2.0 * mu0 / np.maximum(mu0 + mu, 1e-4)
        return (1.0 - w) * mu0 + w * ls

    if phot.brdf == "oren_nayar":
        sig2 = phot.roughness ** 2
        A = 1.0 - 0.5 * sig2 / (sig2 + 0.33)
        B = 0.45 * sig2 / (sig2 + 0.09)
        theta_i = np.arccos(np.clip(mu0, 0.0, 1.0))
        theta_r = np.arccos(np.clip(mu, 0.0, 1.0))
        alpha = np.maximum(theta_i, theta_r)
        beta = np.minimum(theta_i, theta_r)
        # Azimuth difference cosine in tangent plane
        l_tan = sun_dir[None, :] - n_dot_l[:, None] * normals
        v_tan = view_dirs - n_dot_v[:, None] * normals
        l_norm = np.linalg.norm(l_tan, axis=-1)
        v_norm = np.linalg.norm(v_tan, axis=-1)
        cos_dphi = np.where(
            (l_norm > 1e-6) & (v_norm > 1e-6),
            np.einsum("ij,ij->i", l_tan, v_tan) / np.maximum(l_norm * v_norm, 1e-12),
            0.0,
        )
        return mu0 * (A + B * np.maximum(0.0, cos_dphi) * np.sin(alpha) * np.tan(beta))

    if phot.brdf == "diffuse_specular":
        # Lambertian + Blinn-Phong specular lobe
        half_vec = sun_dir[None, :] + view_dirs
        half_vec /= np.maximum(np.linalg.norm(half_vec, axis=-1, keepdims=True), 1e-12)
        n_dot_h = np.maximum(np.einsum("ij,ij->i", normals, half_vec), 0.0)
        spec = phot.spec_weight * (n_dot_h ** phot.spec_power) * np.where(mu0 > 0.0, 1.0, 0.0)
        return mu0 + spec

    raise ValueError(f"Unknown BRDF: {phot.brdf}")


def render_forward_image(
    cam_origin: np.ndarray,
    rays_flat: np.ndarray,
    height: int,
    width: int,
    ss: int,
    sun_dir: np.ndarray,
    body: BodySpec,
    regolith: RegolithSpec,
    phot: PhotometrySpec,
    return_aux: bool = False,
) -> Dict[str, np.ndarray]:
    """Render a calibrated radiance image (height x width) via analytic raytracing + PSF.

    Parameters
    ----------
    cam_origin : (3,) camera center C in ROVER_NAV_FRAME
    rays_flat  : (height*ss*width*ss, 3) unit ray directions from cahvor.build_supersampled_rays
    height, width : native crop dimensions
    ss : supersampling factor per axis
    sun_dir : (3,) unit vector toward sun in ROVER_NAV_FRAME
    """
    n_rays = rays_flat.shape[0]
    origins = cam_origin[None, :]

    # Primary ray intersections
    t_body, n_body, mat_body = intersect_body(origins, rays_flat, body)
    t_soil, n_soil = intersect_regolith(origins, rays_flat, regolith)

    # Depth test: nearest visible surface (object vs. burying regolith)
    hit_body = (t_body < t_soil) & (t_body < INF)
    hit_soil = (~hit_body) & (t_soil < INF)

    t_vis = np.where(hit_body, t_body, np.where(hit_soil, t_soil, INF))
    n_vis = np.where(hit_body[:, None], n_body, n_soil)
    # Mat ID: 0=sky/miss, 1..4=body parts, 10=soil
    mat_vis = np.where(hit_body, mat_body, np.where(hit_soil, 10, 0))

    # 3D hit points
    p_hit = origins + t_vis[:, None] * rays_flat
    view_dirs = -rays_flat  # from surface toward camera

    # Dot products with sun and view
    n_dot_l = np.einsum("ij,j->i", n_vis, sun_dir)
    n_dot_v = np.einsum("ij,ij->i", n_vis, view_dirs)

    # Shadow ray test: cast rays toward sun from all sunlit-facing hits (n_dot_l > 0)
    in_shadow = np.zeros(n_rays, dtype=bool)
    check_mask = (mat_vis > 0) & (n_dot_l > 0.0)
    if np.any(check_mask):
        eps = 2e-5  # 20 micron bias to avoid self-intersection
        sh_origins = p_hit[check_mask] + eps * n_vis[check_mask]
        sh_dirs = np.broadcast_to(sun_dir[None, :], sh_origins.shape)

        t_sh_b, _, _ = intersect_body(sh_origins, sh_dirs, body)
        t_sh_s, _ = intersect_regolith(sh_origins, sh_dirs, regolith)
        occluded = (t_sh_b < INF) | (t_sh_s < INF)
        in_shadow[check_mask] = occluded

    # Direct sunlight contribution
    sun_vis = np.where((n_dot_l > 0.0) & (~in_shadow), 1.0, 0.0)
    brdf_obj = _brdf_factor(n_dot_l, n_dot_v, n_vis, view_dirs, sun_dir, phot)
    # Soil uses simple Lambertian / mild rough reflectance
    brdf_soil = np.maximum(n_dot_l, 0.0)

    # Diffuse Martian skylight (hemisphere visible ~ 0.5*(1 + n . up) where up = [0,0,-1])
    up_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    sky_hemi = 0.5 * (1.0 + np.clip(np.einsum("ij,j->i", n_vis, up_vec), -1.0, 1.0))
    # Inside hollow cavity, sky is strongly occluded
    sky_ao = np.where(mat_vis == 4, phot.cavity_ao * 0.5, sky_hemi)

    albedo_cap = phot.albedo_obj if phot.albedo_cap is None else phot.albedo_cap
    albedo = np.where(
        mat_vis == 10,
        phot.albedo_soil,
        np.where(mat_vis == 2, albedo_cap, phot.albedo_obj),
    )

    direct = np.where(mat_vis == 10, brdf_soil, brdf_obj) * sun_vis
    radiance_sub = np.where(
        mat_vis > 0,
        albedo * (direct + phot.sky_frac * sky_ao),
        phot.albedo_soil * phot.sky_frac,
    )

    # Box-filter downsample from (height*ss, width*ss) to native (height, width)
    rad_2d_sub = radiance_sub.reshape(height, ss, width, ss)
    rad_native_sharp = rad_2d_sub.mean(axis=(1, 3))

    # Apply Mastcam-100 optical PSF
    if phot.psf_sigma_px > 1e-4:
        rad_native = gaussian_filter(rad_native_sharp, sigma=phot.psf_sigma_px, mode="nearest")
    else:
        rad_native = rad_native_sharp

    out: Dict[str, np.ndarray] = {"radiance": rad_native}
    if return_aux:
        out["radiance_sharp"] = rad_native_sharp
        out["body_frac"] = hit_body.reshape(height, ss, width, ss).mean(axis=(1, 3))
        out["shadow_frac"] = (hit_soil & in_shadow).reshape(height, ss, width, ss).mean(axis=(1, 3))
        out["cap_frac"] = (mat_vis == 2).reshape(height, ss, width, ss).mean(axis=(1, 3))
        out["cavity_frac"] = (mat_vis == 4).reshape(height, ss, width, ss).mean(axis=(1, 3))
    return out
