"""Transparent pixel ROI and background-pebble exclusion masks for DRXX forward fitting."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def build_fit_mask(
    u: np.ndarray,
    v: np.ndarray,
    lum_rad: np.ndarray,
    stations: Dict[str, np.ndarray],
    rad_rgb: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Construct reproducible pixel masks on the DRXX crop.

    Returns dict with:
      - 'roi_mask': pixels within the object + cast-shadow + immediate soil collar
      - 'pebble_mask': explicit background clasts/pebbles excluded from soil residual
      - 'zero_dn_mask': PDS missing-constant / dark-clipped pixels (DN == 0 in any band)
      - 'fit_mask': roi_mask & (~pebble_mask) & (~zero_dn_mask)
      - 'object_core_mask': pixels tightly covering the object body & near cap
    """
    # Object core bounding capsule around the A/B/C/D stations
    all_pts = np.vstack([stations["A"], stations["B"], stations["C"], stations["D"]])
    # Distance from each pixel to nearest station
    du = u[:, :, None] - all_pts[None, None, :, 0]
    dv = v[:, :, None] - all_pts[None, None, :, 1]
    min_dist = np.min(np.hypot(du, dv), axis=2)

    # Also include the cast-shadow zone below/right of the near arc (x in [1048, 1098], y in [980, 1012])
    in_shadow_box = (u >= 1046.0) & (u <= 1098.0) & (v >= 975.0) & (v <= 1012.0)

    # ROI: within 10 px of any boundary station OR inside the cast-shadow box
    roi_mask = (min_dist <= 10.0) | in_shadow_box

    # Tight object mask (for separate body-only vs. full-scene diagnostics)
    # Approximate interior: within 5 px of stations OR inside near ellipse (center 1068.3, 985.9, r~20)
    dist_near_c = np.hypot(u - 1068.3, v - 985.9)
    object_core_mask = (min_dist <= 4.0) | (dist_near_c <= 20.0)

    # Exclude known external pebbles/clasts outside the object body that are brighter or darker
    # than smooth soil (e.g., pebble at -45 deg near (1085, 974), bright pebbles along lower-left
    # outside Family D, and bright rocks upper-right of dorsal edge).
    # We define them explicitly by geometric circles so the mask is 100% deterministic and auditable.
    pebble_circles = [
        # (cx, cy, radius_px) in native DRXX coordinates
        (1087.0, 973.0, 4.5),   # -45 deg adjacent pebble (excluded in primary metrology report)
        (1093.5, 984.0, 4.5),   # bright pebble right of near arc
        (1036.0, 987.0, 6.0),   # bright pebble cluster lower-left of Family D
        (1041.0, 998.0, 5.5),   # bright pebble lower-left
        (1048.0, 1006.0, 5.0),  # pebble below shadow
        (1080.0, 945.0, 10.0),  # large bright rock upper-right of dorsal edge
        (1022.0, 942.0, 6.0),   # bright clast upper-left of far end
    ]
    pebble_mask = np.zeros_like(roi_mask, dtype=bool)
    for cx, cy, rad in pebble_circles:
        pebble_mask |= np.hypot(u - cx, v - cy) <= rad

    # Never mask out pixels right on the A/B/C stations (within 1.5 px)
    abc_pts = np.vstack([stations["A"], stations["B"], stations["C"]])
    dist_abc = np.min(
        np.hypot(u[:, :, None] - abc_pts[None, None, :, 0], v[:, :, None] - abc_pts[None, None, :, 1]),
        axis=2,
    )
    pebble_mask &= dist_abc > 1.5

    if rad_rgb is not None:
        zero_dn_mask = np.any(rad_rgb <= 0.0, axis=2)
    else:
        zero_dn_mask = lum_rad <= 0.0

    fit_mask = roi_mask & (~pebble_mask) & (~zero_dn_mask)
    return {
        "roi_mask": roi_mask,
        "pebble_mask": pebble_mask,
        "zero_dn_mask": zero_dn_mask,
        "fit_mask": fit_mask,
        "object_core_mask": object_core_mask,
    }
