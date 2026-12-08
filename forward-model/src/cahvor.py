"""Vectorized Gennery (2006) CAHVOR camera projection and ray generation (with Gennery 1992 linear CAHV).

All 3D coordinates are in ROVER_NAV_FRAME (meters).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def cahvor_project_3d(points_3d: np.ndarray, camera: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D points (..., 3) in ROVER_NAV_FRAME to (u, v) native DRXX pixel coordinates."""
    C = camera["C"]
    A = camera["A"]
    H = camera["H"]
    V = camera["V"]
    O = camera["O"]
    R = camera["R"]

    p = np.asarray(points_3d, dtype=np.float64) - C
    omega = np.einsum("...i,i->...", p, O)
    p_prime = p / omega[..., None]
    lam = p_prime - O
    tau = np.einsum("...i,...i->...", lam, lam)
    mu = R[0] + R[1] * tau + R[2] * (tau * tau)
    p_corr = p + mu[..., None] * (p - omega[..., None] * O)

    denom = np.einsum("...i,i->...", p_corr, A)
    u = np.einsum("...i,i->...", p_corr, H) / denom
    v = np.einsum("...i,i->...", p_corr, V) / denom
    return u, v


def cahv_pixel_to_ray(u: np.ndarray, v: np.ndarray, camera: Dict[str, np.ndarray]) -> np.ndarray:
    """Exact linear CAHV inverse projection from pixel (u, v) to unit ray (..., 3)."""
    A = camera["A"]
    H = camera["H"]
    V = camera["V"]
    u_arr, v_arr = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    va = V - v_arr[..., None] * A
    ha = H - u_arr[..., None] * A
    ray = np.cross(va, ha)
    sign = np.where(np.einsum("...i,i->...", ray, A) < 0.0, -1.0, 1.0)
    ray = ray * sign[..., None]
    norm = np.linalg.norm(ray, axis=-1, keepdims=True)
    return ray / norm


def cahvor_pixel_to_ray(
    u: np.ndarray, v: np.ndarray, camera: Dict[str, np.ndarray], n_iter: int = 8
) -> np.ndarray:
    """Vectorized exact CAHVOR inverse projection from pixel (u, v) to unit ray (..., 3).

    In Gennery's CAHVOR model, the distorted ray p_corr satisfies:
      p_corr = omega * (O + (1 + mu(tau)) * lam)
    where lam = (p / omega) - O, tau = |lam|^2, and mu(tau) = R0 + R1*tau + R2*tau^2.
    Given linear CAHV ray r_d parallel to p_corr, we have:
      lam_d = (r_d / (r_d . O)) - O = (1 + mu(tau)) * lam
    so |lam_d| = (1 + mu(tau)) * sqrt(tau). Solving for tau via Newton iteration
    recovers lam = lam_d / (1 + mu(tau)) and unit ray = normalize(O + lam).
    """
    O = camera["O"]
    R0, R1, R2 = float(camera["R"][0]), float(camera["R"][1]), float(camera["R"][2])

    r_d = cahv_pixel_to_ray(u, v, camera)
    omega_d = np.einsum("...i,i->...", r_d, O)
    lam_d = r_d / omega_d[..., None] - O
    tau_d = np.einsum("...i,...i->...", lam_d, lam_d)

    # Solve f(tau) = tau * (1 + R0 + R1*tau + R2*tau^2)^2 - tau_d = 0
    tau = tau_d.copy()
    for _ in range(n_iter):
        g = 1.0 + R0 + R1 * tau + R2 * (tau * tau)
        dg = R1 + 2.0 * R2 * tau
        f = tau * (g * g) - tau_d
        df = (g * g) + 2.0 * tau * g * dg
        tau = np.maximum(0.0, tau - f / np.maximum(df, 1e-15))

    g = 1.0 + R0 + R1 * tau + R2 * (tau * tau)
    lam = lam_d / g[..., None]
    ray = O + lam
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def build_supersampled_rays(
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    camera: Dict[str, np.ndarray],
    ss: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate supersampled ray directions for crop [x0:x1, y0:y1] at ss x ss subpixels.

    Pixel center (i, j) spans [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5].
    Returns (rays_flat [N, 3], u_sub [H*ss, W*ss], v_sub [H*ss, W*ss]).
    """
    w = x1 - x0
    h = y1 - y0
    offsets = (np.arange(ss, dtype=np.float64) + 0.5) / ss - 0.5
    u_1d = (np.arange(x0, x1, dtype=np.float64)[:, None] + offsets[None, :]).ravel()
    v_1d = (np.arange(y0, y1, dtype=np.float64)[:, None] + offsets[None, :]).ravel()
    uu, vv = np.meshgrid(u_1d, v_1d)
    rays = cahvor_pixel_to_ray(uu, vv, camera)
    return rays.reshape(-1, 3), uu, vv


def compute_initial_cylinder_pose(
    camera: Dict[str, np.ndarray],
    sun_dir: np.ndarray,
    range_m: float = 3.957,
) -> Dict[str, np.ndarray | float]:
    """Derive initial 3D cylinder pose from frozen metrology parameters and test sun vs. near-cap normal.

    Combines the M1 joint near-cap centre and projected spacing:
      near centre = (1068.3015, 985.9459) px, L_proj = 40.8622 px (~11.97 mm)
    with the standalone dorsal-locked near-ellipse cross-section and dorsal angle:
      semi-major a = 20.0290 px, semi-minor b = 16.8458 px (b/a = 0.8411),
      dorsal angle theta_2d = 28.8948 deg (pure M1 uses a=19.9925, b=15.7391, theta=30.3152 deg).
    """
    u_near, v_near = 1068.3015, 985.9459
    a_px = 20.0290
    b_px = 16.8458
    l_proj_px = 40.8622
    theta_2d = np.radians(28.8948)

    # Central ray to near cap centre
    r_near = cahvor_pixel_to_ray(u_near, v_near, camera)
    p_near = camera["C"] + range_m * r_near

    # Local image-plane tangent basis (e_u right, e_v down) orthogonal to r_near
    r_u = cahvor_pixel_to_ray(u_near + 1.0, v_near, camera) - r_near
    r_v = cahvor_pixel_to_ray(u_near, v_near + 1.0, camera) - r_near
    px_scale_m = float(range_m * 0.5 * (np.linalg.norm(r_u) + np.linalg.norm(r_v)))
    e_u = r_u / np.linalg.norm(r_u)
    e_v = r_v / np.linalg.norm(r_v)
    e_v = e_v - np.dot(e_v, e_u) * e_u
    e_v /= np.linalg.norm(e_v)

    # In the image, near end is at bottom-right (1068, 986), far end is at upper-left (1036, 965).
    # So the vector from near -> far in image plane is (-cos(theta), -sin(theta)).
    dir_2d_to_far = -np.cos(theta_2d) * e_u - np.sin(theta_2d) * e_v
    dir_2d_to_far /= np.linalg.norm(dir_2d_to_far)

    # Foreshortening: b/a = |axis . r_near| = sin(tilt_from_image_plane) = cos(angle_to_view_ray)
    # Wait: for a circle of radius R whose normal n_cap is at angle alpha from view ray (-r_near),
    # projected minor axis is b = R * |cos(alpha)| = R * |n_cap . r_near|.
    # Since near end is closer to camera than far end (axis goes away from camera toward far end),
    # axis_to_far . r_near = +b/a > 0, and near-cap outward normal n_near = -axis_to_far points toward camera!
    cos_alpha = b_px / a_px  # ~0.8411 -> alpha ~ 32.75 deg from view ray
    sin_alpha = np.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))  # ~0.5409

    # Two sign ambiguities exist for axis tilt along the line of sight:
    # Branch +1: far end is FURTHER from camera than near end (axis_to_far . r_near > 0)
    # Branch -1: far end is CLOSER to camera than near end (axis_to_far . r_near < 0)
    axis_far_away = cos_alpha * r_near + sin_alpha * dir_2d_to_far
    axis_far_away /= np.linalg.norm(axis_far_away)

    axis_far_closer = -cos_alpha * r_near + sin_alpha * dir_2d_to_far
    axis_far_closer /= np.linalg.norm(axis_far_closer)

    # For the near cap facing the camera, outward normal has n_near . (-r_near) > 0:
    n_near_away = -axis_far_away
    n_near_closer = axis_far_closer

    radius_m = a_px * px_scale_m
    length_m = (l_proj_px * px_scale_m) / max(sin_alpha, 1e-6)

    # Pure M1 pose check (a=19.9925, b=15.7391, theta=30.3152 deg) for completeness
    cos_m1 = 15.739128268362219 / 19.992536102860335
    sin_m1 = np.sqrt(max(0.0, 1.0 - cos_m1 * cos_m1))
    th_m1 = np.radians(30.31517080003852)
    dir_m1 = -np.cos(th_m1) * e_u - np.sin(th_m1) * e_v
    dir_m1 /= np.linalg.norm(dir_m1)
    ax_m1 = cos_m1 * r_near + sin_m1 * dir_m1
    ax_m1 /= np.linalg.norm(ax_m1)

    # Sun direction in step2_camera_geometry.json: check whether sun_dir points TOWARD the sun!
    # In ROVER_NAV_FRAME (+Z is DOWN), sun elevation is +69.8 deg UP, and sun_dir[2] = -0.8198 < 0,
    # confirming sun_dir points FROM ground TOWARD the sun.
    return {
        "p_near": p_near,
        "r_near": r_near,
        "px_scale_m": px_scale_m,
        "radius_m": radius_m,
        "length_m": length_m,
        "axis_far_away": axis_far_away,
        "axis_far_closer": axis_far_closer,
        "n_near_away_dot_sun": float(np.dot(n_near_away, sun_dir)),
        "n_near_closer_dot_sun": float(np.dot(n_near_closer, sun_dir)),
        "n_near_pure_m1_dot_sun": float(np.dot(-ax_m1, sun_dir)),
        "e_u": e_u,
        "e_v": e_v,
    }
