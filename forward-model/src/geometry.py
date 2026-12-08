"""Vectorized analytic 3D ray-surface intersection primitives in ROVER_NAV_FRAME.

Supports:
  - Perpendicular-cut finite circular cylinder (solid or hollow cavity)
  - Perpendicular-cut tapered circular frustum
  - Oblique-cut constant-radius circular cylinder
  - Triaxial ellipsoid (natural rock/concretion control)
  - Tilted regolith ground plane with optional smooth quadratic berm/burial profile
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

INF = 1e12


def orthonormal_basis_from_axis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal basis (e1, e2, axis_unit) with deterministic gauge."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # rover-up (-Z)
    if abs(np.dot(k, ref)) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = np.cross(ref, k)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(k, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2, k


@dataclass
class BodySpec:
    """Parametric 3D object specification in ROVER_NAV_FRAME (meters).

    Local cylinder/frustum coordinate s runs from s=0 (near end) to s=length (far end)
    along unit axis `axis`.
    """

    kind: str  # "perp_cylinder", "perp_frustum", "oblique_cylinder", "hollow_cylinder", "ellipsoid"
    p_near: np.ndarray  # (3,) near-cap center (or ellipsoid center)
    axis: np.ndarray  # (3,) unit vector from near end toward far end
    r_near: float  # meters
    length: float  # meters
    r_far: Optional[float] = None  # meters (for frustum; defaults to r_near)
    # Oblique cap tilt parameters (tangent slopes along e1, e2 in local frame):
    # Front cap plane: s = front_tx * x_loc + front_ty * y_loc
    # Rear cap plane:  s = length + rear_tx * x_loc + rear_ty * y_loc
    front_tx: float = 0.0
    front_ty: float = 0.0
    rear_tx: float = 0.0
    rear_ty: float = 0.0
    # Hollow cylinder parameters (only used when kind == "hollow_cylinder")
    wall_thickness: float = 0.0012  # meters (~1.2 mm)
    cavity_depth: float = 0.015  # meters
    # Ellipsoid semi-axes (only used when kind == "ellipsoid": a_x=r_near, a_y=ellip_ry, a_z=length/2)
    ellip_ry: Optional[float] = None


@dataclass
class RegolithSpec:
    """Tilted regolith surface anchored relative to body near center, with optional quadratic berm.

    Surface equation in local ground frame (gx, gy, gz) where gz is upward along `normal`:
      gz = c_x2 * gx^2 + c_y2 * gy^2 + c_xy * gx * gy
    For a pure flat tilted plane, c_x2 = c_y2 = c_xy = 0.
    """

    anchor: np.ndarray  # (3,) point on ground plane
    normal: np.ndarray  # (3,) unit normal pointing UP (roughly toward -Z in ROVER_NAV_FRAME)
    c_x2: float = 0.0  # m^-1
    c_y2: float = 0.0  # m^-1
    c_xy: float = 0.0  # m^-1


def _update_hit(
    best_t: np.ndarray,
    best_n: np.ndarray,
    best_mat: np.ndarray,
    t_cand: np.ndarray,
    n_cand: np.ndarray,
    mat_id: int,
    valid: np.ndarray,
) -> None:
    """In-place nearest-hit update."""
    better = valid & (t_cand > 1e-6) & (t_cand < best_t)
    if np.any(better):
        best_t[better] = t_cand[better]
        best_n[better] = n_cand[better]
        best_mat[better] = mat_id


def intersect_frustum_or_cylinder(
    origins: np.ndarray,
    dirs: np.ndarray,
    body: BodySpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic ray intersection with cylinder, frustum, oblique cylinder, or hollow cylinder.

    origins: (N, 3) or (1, 3)
    dirs:    (N, 3) unit ray directions
    Returns: (t_hit [N], normal [N, 3], mat_id [N])
      mat_id: 0 = miss, 1 = outer side, 2 = near cap/rim, 3 = far cap, 4 = inner cavity wall/floor
    """
    n_rays = dirs.shape[0]
    e1, e2, k = orthonormal_basis_from_axis(body.axis)

    # Transform rays into local body frame: origin at p_near, z = s along axis
    rel_o = origins - body.p_near[None, :]
    ox = np.einsum("ij,j->i", rel_o, e1)
    oy = np.einsum("ij,j->i", rel_o, e2)
    oz = np.einsum("ij,j->i", rel_o, k)
    if ox.shape[0] == 1 and n_rays > 1:
        ox = np.broadcast_to(ox, (n_rays,))
        oy = np.broadcast_to(oy, (n_rays,))
        oz = np.broadcast_to(oz, (n_rays,))

    dx = np.einsum("ij,j->i", dirs, e1)
    dy = np.einsum("ij,j->i", dirs, e2)
    dz = np.einsum("ij,j->i", dirs, k)

    best_t = np.full(n_rays, INF, dtype=np.float64)
    best_n_loc = np.zeros((n_rays, 3), dtype=np.float64)
    best_mat = np.zeros(n_rays, dtype=np.int32)

    r0 = float(body.r_near)
    L = float(body.length)
    r1 = float(body.r_far) if (body.kind == "perp_frustum" and body.r_far is not None) else r0
    slope = (r1 - r0) / max(L, 1e-9)

    ftx, fty = (body.front_tx, body.front_ty) if body.kind == "oblique_cylinder" else (0.0, 0.0)
    rtx, rty = (body.rear_tx, body.rear_ty) if body.kind == "oblique_cylinder" else (0.0, 0.0)

    # 1. Outer lateral surface: x^2 + y^2 = (r0 + slope * z)^2
    A = dx * dx + dy * dy - (slope * dz) ** 2
    r_oz = r0 + slope * oz
    B = 2.0 * (ox * dx + oy * dy - r_oz * slope * dz)
    C = ox * ox + oy * oy - r_oz * r_oz

    disc = B * B - 4.0 * A * C
    has_roots = (disc >= 0.0) & (np.abs(A) > 1e-14)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    inv_2A = np.where(has_roots, 0.5 / np.where(has_roots, A, 1.0), 0.0)

    for sign in (-1.0, 1.0):
        t_c = (-B + sign * sqrt_disc) * inv_2A
        xh = ox + t_c * dx
        yh = oy + t_c * dy
        zh = oz + t_c * dz
        z_min = ftx * xh + fty * yh
        z_max = L + rtx * xh + rty * yh
        valid = has_roots & (t_c > 1e-6) & (zh >= z_min) & (zh <= z_max)
        if np.any(valid):
            rh = np.maximum(r0 + slope * zh, 1e-9)
            nx = xh
            ny = yh
            nz = -slope * rh
            nn = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
            n_loc = np.stack([nx / nn, ny / nn, nz / nn], axis=-1)
            # Ensure outward normal
            _update_hit(best_t, best_n_loc, best_mat, t_c, n_loc, 1, valid)

    # 2. Near cap (z = ftx*x + fty*y)
    # Plane normal pointing outward (toward -z): (ftx, fty, -1)
    n_front = np.array([ftx, fty, -1.0], dtype=np.float64)
    n_front /= np.linalg.norm(n_front)
    denom_f = dx * n_front[0] + dy * n_front[1] + dz * n_front[2]
    num_f = -(ox * n_front[0] + oy * n_front[1] + oz * n_front[2])
    valid_denom_f = np.abs(denom_f) > 1e-12
    t_f = np.where(valid_denom_f, num_f / np.where(valid_denom_f, denom_f, 1.0), -1.0)
    xf = ox + t_f * dx
    yf = oy + t_f * dy
    zf = oz + t_f * dz
    rf_max = r0 + slope * zf
    r2_f = xf * xf + yf * yf

    if body.kind == "hollow_cylinder":
        r_inner = max(1e-5, r0 - float(body.wall_thickness))
        # Annular rim on front face
        valid_f = valid_denom_f & (t_f > 1e-6) & (r2_f <= rf_max * rf_max) & (r2_f >= r_inner * r_inner)
    else:
        valid_f = valid_denom_f & (t_f > 1e-6) & (r2_f <= rf_max * rf_max)

    if np.any(valid_f):
        n_loc = np.broadcast_to(n_front[None, :], (n_rays, 3))
        _update_hit(best_t, best_n_loc, best_mat, t_f, n_loc, 2, valid_f)

    # 3. Far cap (z = L + rtx*x + rty*y), outward normal (-rtx, -rty, +1)
    n_rear = np.array([-rtx, -rty, 1.0], dtype=np.float64)
    n_rear /= np.linalg.norm(n_rear)
    denom_r = dx * n_rear[0] + dy * n_rear[1] + dz * n_rear[2]
    num_r = (L - oz) * n_rear[2] - ox * n_rear[0] - oy * n_rear[1]
    valid_denom_r = np.abs(denom_r) > 1e-12
    t_r = np.where(valid_denom_r, num_r / np.where(valid_denom_r, denom_r, 1.0), -1.0)
    xr = ox + t_r * dx
    yr = oy + t_r * dy
    zr = oz + t_r * dz
    rr_max = r0 + slope * zr
    valid_r = valid_denom_r & (t_r > 1e-6) & (xr * xr + yr * yr <= rr_max * rr_max)
    if np.any(valid_r):
        n_loc = np.broadcast_to(n_rear[None, :], (n_rays, 3))
        _update_hit(best_t, best_n_loc, best_mat, t_r, n_loc, 3, valid_r)

    # 4. Hollow cavity interior (inner cylinder wall + recessed floor at z = cavity_depth)
    if body.kind == "hollow_cylinder":
        r_in = max(1e-5, r0 - float(body.wall_thickness))
        z_floor = min(L - 1e-4, max(1e-4, float(body.cavity_depth)))
        Ai = dx * dx + dy * dy
        Bi = 2.0 * (ox * dx + oy * dy)
        Ci = ox * ox + oy * oy - r_in * r_in
        disc_i = Bi * Bi - 4.0 * Ai * Ci
        has_i = (disc_i >= 0.0) & (Ai > 1e-14)
        sd_i = np.sqrt(np.maximum(disc_i, 0.0))
        inv_2Ai = np.where(has_i, 0.5 / np.where(has_i, Ai, 1.0), 0.0)
        for sign in (-1.0, 1.0):
            ti = (-Bi + sign * sd_i) * inv_2Ai
            xi = ox + ti * dx
            yi = oy + ti * dy
            zi = oz + ti * dz
            valid_i = has_i & (ti > 1e-6) & (zi >= 0.0) & (zi <= z_floor)
            if np.any(valid_i):
                # Inward normal pointing toward cylinder axis
                rr = np.maximum(np.hypot(xi, yi), 1e-9)
                n_loc = np.stack([-xi / rr, -yi / rr, np.zeros_like(xi)], axis=-1)
                # Only hit the interior wall from inside (ray dot n_loc < 0)
                facing = (dx * n_loc[:, 0] + dy * n_loc[:, 1]) < 0.0
                _update_hit(best_t, best_n_loc, best_mat, ti, n_loc, 4, valid_i & facing)

        # Cavity floor at z = z_floor, normal pointing toward -z (out of cavity)
        valid_dz = np.abs(dz) > 1e-12
        tf_in = np.where(valid_dz, (z_floor - oz) / np.where(valid_dz, dz, 1.0), -1.0)
        xf_in = ox + tf_in * dx
        yf_in = oy + tf_in * dy
        valid_floor = valid_dz & (tf_in > 1e-6) & (xf_in * xf_in + yf_in * yf_in <= r_in * r_in) & (dz > 0.0)
        if np.any(valid_floor):
            n_loc = np.broadcast_to(np.array([[0.0, 0.0, -1.0]]), (n_rays, 3))
            _update_hit(best_t, best_n_loc, best_mat, tf_in, n_loc, 4, valid_floor)

    # Transform best normals back to ROVER_NAV_FRAME
    normal_world = (
        best_n_loc[:, 0:1] * e1[None, :]
        + best_n_loc[:, 1:2] * e2[None, :]
        + best_n_loc[:, 2:3] * k[None, :]
    )
    return best_t, normal_world, best_mat


def intersect_ellipsoid(
    origins: np.ndarray,
    dirs: np.ndarray,
    body: BodySpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic ray-ellipsoid intersection (natural rock/concretion control).

    Ellipsoid is centered at p_near + 0.5 * length * axis, with semi-axes:
      ax = r_near, ay = ellip_ry (or r_near), az = 0.5 * length.
    """
    n_rays = dirs.shape[0]
    e1, e2, k = orthonormal_basis_from_axis(body.axis)
    center = body.p_near + 0.5 * body.length * k
    ax = float(body.r_near)
    ay = float(body.ellip_ry) if body.ellip_ry is not None else ax
    az = 0.5 * float(body.length)

    rel_o = origins - center[None, :]
    ox = np.einsum("ij,j->i", rel_o, e1)
    oy = np.einsum("ij,j->i", rel_o, e2)
    oz = np.einsum("ij,j->i", rel_o, k)
    if ox.shape[0] == 1 and n_rays > 1:
        ox = np.broadcast_to(ox, (n_rays,))
        oy = np.broadcast_to(oy, (n_rays,))
        oz = np.broadcast_to(oz, (n_rays,))

    dx = np.einsum("ij,j->i", dirs, e1)
    dy = np.einsum("ij,j->i", dirs, e2)
    dz = np.einsum("ij,j->i", dirs, k)

    sx, sy, sz = 1.0 / ax, 1.0 / ay, 1.0 / az
    oxs, oys, ozs = ox * sx, oy * sy, oz * sz
    dxs, dys, dzs = dx * sx, dy * sy, dz * sz

    A = dxs * dxs + dys * dys + dzs * dzs
    B = 2.0 * (oxs * dxs + oys * dys + ozs * dzs)
    C = oxs * oxs + oys * oys + ozs * ozs - 1.0
    disc = B * B - 4.0 * A * C
    valid = disc >= 0.0
    sd = np.sqrt(np.maximum(disc, 0.0))
    t0 = np.where(valid, (-B - sd) / (2.0 * A), INF)
    t1 = np.where(valid, (-B + sd) / (2.0 * A), INF)
    t_hit = np.where(t0 > 1e-6, t0, np.where(t1 > 1e-6, t1, INF))
    hit = valid & (t_hit < INF)

    xh = ox + t_hit * dx
    yh = oy + t_hit * dy
    zh = oz + t_hit * dz
    nx = xh * (sx * sx)
    ny = yh * (sy * sy)
    nz = zh * (sz * sz)
    nn = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
    normal_world = (
        (nx / nn)[:, None] * e1[None, :]
        + (ny / nn)[:, None] * e2[None, :]
        + (nz / nn)[:, None] * k[None, :]
    )
    mat_id = np.where(hit, 1, 0).astype(np.int32)
    return t_hit, normal_world, mat_id


def intersect_body(
    origins: np.ndarray,
    dirs: np.ndarray,
    body: BodySpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch ray-body intersection."""
    if body.kind == "ellipsoid":
        return intersect_ellipsoid(origins, dirs, body)
    return intersect_frustum_or_cylinder(origins, dirs, body)


def intersect_regolith(
    origins: np.ndarray,
    dirs: np.ndarray,
    regolith: RegolithSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytic ray intersection with tilted regolith plane (or smooth quadratic berm).

    Returns (t_hit [N], normal [N, 3]). Misses have t_hit = INF.
    """
    n_rays = dirs.shape[0]
    g1, g2, gn = orthonormal_basis_from_axis(regolith.normal)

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

    # Pure plane fast path
    if regolith.c_x2 == 0.0 and regolith.c_y2 == 0.0 and regolith.c_xy == 0.0:
        valid = np.abs(dz) > 1e-12
        t = np.where(valid, -oz / np.where(valid, dz, 1.0), INF)
        t = np.where(t > 1e-6, t, INF)
        normal_world = np.broadcast_to(gn[None, :], (n_rays, 3)).copy()
        return t, normal_world

    # Quadratic heightfield: F(t) = (oz + t*dz) - (c_x2*x^2 + c_y2*y^2 + c_xy*x*y) = 0
    # Use 4 Newton iterations initialized from the flat plane hit t0 = -oz / dz so that
    # the root is strictly continuous as curvature -> 0 and never jumps to the far branch.
    valid_p = np.abs(dz) > 1e-12
    t = np.where(valid_p, -oz / np.where(valid_p, dz, 1.0), INF)
    valid = valid_p & (t > 1e-6) & (t < 1e4)
    cx2, cy2, cxy = regolith.c_x2, regolith.c_y2, regolith.c_xy
    for _ in range(4):
        xh = ox + t * dx
        yh = oy + t * dy
        zh = oz + t * dz
        f = zh - (cx2 * xh * xh + cy2 * yh * yh + cxy * xh * yh)
        df = dz - (2.0 * cx2 * xh * dx + 2.0 * cy2 * yh * dy + cxy * (xh * dy + yh * dx))
        step = np.where(valid & (np.abs(df) > 1e-10), f / np.where(np.abs(df) > 1e-10, df, 1.0), 0.0)
        t = np.where(valid, t - np.clip(step, -0.05, 0.05), INF)
    t = np.where(valid & (t > 1e-6), t, INF)

    xh = ox + t * dx
    yh = oy + t * dy
    dfdx = 2.0 * cx2 * xh + cxy * yh
    dfdy = 2.0 * cy2 * yh + cxy * xh
    nx = -dfdx
    ny = -dfdy
    nz = np.ones_like(nx)
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_world = (
        (nx / nn)[:, None] * g1[None, :]
        + (ny / nn)[:, None] * g2[None, :]
        + (nz / nn)[:, None] * gn[None, :]
    )
    return t, normal_world
