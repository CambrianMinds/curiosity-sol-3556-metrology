"""PDS DRXX radiance I/O and frozen metrology coordinate loaders.

Loads calibrated Mastcam-100 DRXX radiance either from a full PDS archive directory
(configured via the SOL3556_PDS_DIR environment variable) or from the self-contained
bundled crop archive `forward-model/data/calibrated_crops.npz`.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METROLOGY_DIR = PROJECT_ROOT / "metrology"
CURIOSITY_DIR = METROLOGY_DIR  # backwards-compatible alias
BUNDLED_CROPS_PATH = PROJECT_ROOT / "forward-model" / "data" / "calibrated_crops.npz"

# Radiance scaling factors from 3556MR1025170721700585C00_DRXX.LBL (W m^-2 sr^-1 nm^-1 / DN)
RAD_SCALE_RGB = np.array([1.201e-04, 1.112e-04, 1.037e-04], dtype=np.float64)

# Standard analysis crop around the Sol 3556 object in native DRXX coordinates
DEFAULT_CROP_X0 = 1015
DEFAULT_CROP_X1 = 1110  # exclusive -> width 95
DEFAULT_CROP_Y0 = 935
DEFAULT_CROP_Y1 = 1020  # exclusive -> height 85


def _resolve_drxx_img_path() -> Optional[Path]:
    env_dir = os.environ.get("SOL3556_PDS_DIR")
    if env_dir:
        cand = Path(env_dir) / "3556MR1025170721700585C00_DRXX.IMG"
        if cand.is_file():
            return cand
    return None


def load_drxx_full() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load full 1184x1328x3 DRXX image when SOL3556_PDS_DIR is configured."""
    img_path = _resolve_drxx_img_path()
    if img_path is None:
        raise FileNotFoundError(
            "Full DRXX PDS image not configured; set SOL3556_PDS_DIR or use load_drxx_crop()."
        )
    raw = np.fromfile(img_path, dtype=">u2").reshape((3, 1184, 1328))
    dn_rgb = np.transpose(raw, (1, 2, 0)).astype(np.float64)
    rad_rgb = dn_rgb * RAD_SCALE_RGB[None, None, :]
    lum_rad = rad_rgb.mean(axis=2)
    return dn_rgb, rad_rgb, lum_rad


def load_drxx_crop(
    x0: int = DEFAULT_CROP_X0,
    x1: int = DEFAULT_CROP_X1,
    y0: int = DEFAULT_CROP_Y0,
    y1: int = DEFAULT_CROP_Y1,
) -> Dict[str, np.ndarray | int]:
    """Load calibrated DRXX crop and native pixel coordinate grids (u=x, v=y)."""
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    uu, vv = np.meshgrid(xs, ys)

    img_path = _resolve_drxx_img_path()
    if img_path is not None:
        dn_rgb, rad_rgb, lum_rad = load_drxx_full()
        return {
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
            "width": x1 - x0,
            "height": y1 - y0,
            "u": uu,
            "v": vv,
            "dn_rgb": dn_rgb[y0:y1, x0:x1, :].copy(),
            "rad_rgb": rad_rgb[y0:y1, x0:x1, :].copy(),
            "lum_rad": lum_rad[y0:y1, x0:x1].copy(),
        }

    if not BUNDLED_CROPS_PATH.is_file():
        raise FileNotFoundError(f"Bundled calibrated crops not found: {BUNDLED_CROPS_PATH}")
    z = np.load(BUNDLED_CROPS_PATH)
    bx0, bx1, by0, by1 = int(z["drxx_x0"]), int(z["drxx_x1"]), int(z["drxx_y0"]), int(z["drxx_y1"])
    if not (bx0 <= x0 < x1 <= bx1 and by0 <= y0 < y1 <= by1):
        raise ValueError(
            f"Requested crop [{x0}:{x1}, {y0}:{y1}] exceeds bundled crop [{bx0}:{bx1}, {by0}:{by1}]."
        )
    sx = slice(x0 - bx0, x1 - bx0)
    sy = slice(y0 - by0, y1 - by0)
    return {
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "width": x1 - x0,
        "height": y1 - y0,
        "u": uu,
        "v": vv,
        "dn_rgb": z["drxx_dn_rgb"][sy, sx, :].copy(),
        "rad_rgb": z["drxx_rad_rgb"][sy, sx, :].copy(),
        "lum_rad": z["drxx_lum_rad"][sy, sx].copy(),
    }


def load_camera_geometry() -> Dict:
    """Load frozen step2_camera_geometry.json with numpy arrays for CAHVOR and sun."""
    path = METROLOGY_DIR / "sources" / "step2_camera_geometry.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cam = data["camera"]
    for key in ("C", "A", "H", "V", "O", "R"):
        cam[key] = np.asarray(cam[key], dtype=np.float64)
    data["sun_dir"] = np.asarray(
        data["solar_illumination_geometry"]["sun_direction_rover_nav"], dtype=np.float64
    )
    data["sun_dir"] = data["sun_dir"] / np.linalg.norm(data["sun_dir"])
    return data


def load_step3_radiometry() -> Dict:
    """Load frozen radiometry, noise, and PSF statistics from step3_features.json."""
    path = METROLOGY_DIR / "sources" / "step3_features.json"
    return json.loads(path.read_text(encoding="utf-8"))["radiometry_and_noise"]


def load_boundary_stations() -> Dict[str, np.ndarray]:
    """Load frozen 111-station boundary-coordinates.csv grouped by family (A, B, C, D)."""
    path = METROLOGY_DIR / "data" / "boundary-coordinates.csv"
    groups: Dict[str, list] = {"A": [], "B": [], "C": [], "D": []}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fam = row["family"].strip()
            groups[fam].append([float(row["x_px"]), float(row["y_px"])])
    return {k: np.asarray(v, dtype=np.float64) for k, v in groups.items()}
