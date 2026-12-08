"""Unit tests for CAHVOR projection, analytic ray intersections, and photometric forward model."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

import cahvor
import fit
import geometry
import io_pds
import masks
import photometry


class TestForwardModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = io_pds.load_camera_geometry()
        cls.cam = cls.geom["camera"]
        cls.sun = cls.geom["sun_dir"]
        cls.crop = io_pds.load_drxx_crop()

    def test_cahvor_roundtrip(self) -> None:
        u = self.crop["u"]
        v = self.crop["v"]
        rays = cahvor.cahvor_pixel_to_ray(u, v, self.cam)
        u2, v2 = cahvor.cahvor_project_3d(self.cam["C"] + 3.957 * rays, self.cam)
        max_err = float(np.max(np.hypot(u2 - u, v2 - v)))
        self.assertLess(max_err, 1e-6)

    def test_cylinder_intersection_analytic(self) -> None:
        body = geometry.BodySpec(
            kind="perp_cylinder",
            p_near=np.array([0.0, 0.0, 0.0]),
            axis=np.array([0.0, 0.0, 1.0]),
            r_near=1.0,
            length=4.0,
        )
        # Ray hitting side from -X at z=2 -> hits at x=-1, t=4, normal=(-1,0,0)
        origins = np.array([[-5.0, 0.0, 2.0], [0.0, 0.0, -3.0], [5.0, 5.0, 2.0]])
        dirs = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        t, n, m = geometry.intersect_body(origins, dirs, body)
        self.assertAlmostEqual(float(t[0]), 4.0, places=9)
        self.assertEqual(int(m[0]), 1)
        np.testing.assert_allclose(n[0], [-1.0, 0.0, 0.0], atol=1e-9)
        # Ray hitting front cap from -Z -> hits at z=0, t=3, normal=(0,0,-1)
        self.assertAlmostEqual(float(t[1]), 3.0, places=9)
        self.assertEqual(int(m[1]), 2)
        np.testing.assert_allclose(n[1], [0.0, 0.0, -1.0], atol=1e-9)
        # Miss ray
        self.assertEqual(int(m[2]), 0)

    def test_frustum_and_hollow_cylinder(self) -> None:
        frustum = geometry.BodySpec(
            kind="perp_frustum",
            p_near=np.array([0.0, 0.0, 0.0]),
            axis=np.array([0.0, 0.0, 1.0]),
            r_near=2.0,
            r_far=1.0,
            length=4.0,
        )
        # At z=2 (midpoint), radius is 1.5 -> ray from (-5, 0, 2) along +X hits at x=-1.5, t=3.5
        t, n, m = geometry.intersect_body(
            np.array([[-5.0, 0.0, 2.0]]), np.array([[1.0, 0.0, 0.0]]), frustum
        )
        self.assertAlmostEqual(float(t[0]), 3.5, places=9)
        self.assertEqual(int(m[0]), 1)
        self.assertGreater(float(n[0, 2]), 0.0)  # outward normal tilts slightly toward +z

        hollow = geometry.BodySpec(
            kind="hollow_cylinder",
            p_near=np.array([0.0, 0.0, 0.0]),
            axis=np.array([0.0, 0.0, 1.0]),
            r_near=1.0,
            length=4.0,
            wall_thickness=0.2,
            cavity_depth=2.5,
        )
        # Ray down center axis hits recessed cavity floor at z=2.5 -> t=5.5
        # Ray at x=0.9 hits annular front rim at z=0 -> t=3.0
        origins = np.array([[0.0, 0.0, -3.0], [0.9, 0.0, -3.0]])
        dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        t, n, m = geometry.intersect_body(origins, dirs, hollow)
        self.assertAlmostEqual(float(t[0]), 5.5, places=9)
        self.assertEqual(int(m[0]), 4)
        self.assertAlmostEqual(float(t[1]), 3.0, places=9)
        self.assertEqual(int(m[1]), 2)

    def test_render_speed_and_shadow_conservation(self) -> None:
        pose = cahvor.compute_initial_cylinder_pose(self.cam, self.sun)
        body = geometry.BodySpec(
            kind="perp_cylinder",
            p_near=pose["p_near"],
            axis=pose["axis_far_away"],
            r_near=float(pose["radius_m"]),
            length=float(pose["length_m"]),
        )
        regolith = geometry.RegolithSpec(
            anchor=pose["p_near"] + np.array([0.0, 0.0, 0.005]),
            normal=np.array([0.0, 0.0, -1.0]),
        )
        phot = photometry.PhotometrySpec()
        ss = 4
        rays_flat, _, _ = cahvor.build_supersampled_rays(
            self.crop["x0"], self.crop["x1"], self.crop["y0"], self.crop["y1"], self.cam, ss=ss
        )
        t0 = time.perf_counter()
        out = photometry.render_forward_image(
            self.cam["C"],
            rays_flat,
            self.crop["height"],
            self.crop["width"],
            ss,
            self.sun,
            body,
            regolith,
            phot,
            return_aux=True,
        )
        dt = time.perf_counter() - t0
        rad = out["radiance"]
        self.assertEqual(rad.shape, (self.crop["height"], self.crop["width"]))
        self.assertTrue(np.all(np.isfinite(rad)))
        self.assertGreater(float(out["body_frac"].sum()), 200.0)
        self.assertGreater(float(out["shadow_frac"].sum()), 20.0)
        print(
            f"\n[Benchmark] 4x4 render ({self.crop['height']}x{self.crop['width']}): "
            f"{dt*1000:.1f} ms | body_px={out['body_frac'].sum():.1f} | "
            f"shadow_px={out['shadow_frac'].sum():.1f} | rad=[{rad.min():.4f}, {rad.max():.4f}]"
        )

    def test_zero_dn_mask_and_rear_top_geometry(self) -> None:
        stations = io_pds.load_boundary_stations()
        md_all = masks.build_fit_mask(self.crop["u"], self.crop["v"], self.crop["lum_rad"], stations)
        md_clean = masks.build_fit_mask(
            self.crop["u"], self.crop["v"], self.crop["lum_rad"], stations, rad_rgb=self.crop["rad_rgb"]
        )
        self.assertEqual(int(md_all["fit_mask"].sum()), 3832)
        self.assertEqual(int(md_clean["zero_dn_mask"].sum()), 18)
        self.assertEqual(int(md_clean["fit_mask"].sum()), 3828)

        # Tilted cylinder rear-rim height above horizontal soil must equal r * sqrt(1 - (k . n)^2)
        axis_tilted = np.array([0.8, 0.0, 0.6], dtype=np.float64)  # unit vector, k . n = -0.6
        body = geometry.BodySpec(
            kind="perp_cylinder",
            p_near=np.array([0.0, 0.0, 0.0]),
            axis=axis_tilted,
            r_near=0.010,
            length=0.0,
        )
        reg = geometry.RegolithSpec(anchor=np.array([0.0, 0.0, 0.0]), normal=np.array([0.0, 0.0, -1.0]))
        h_top = fit.rear_top_height_above_soil(body, reg)
        self.assertAlmostEqual(h_top, 0.010 * 0.8, places=12)

    def test_synthetic_self_recovery(self) -> None:
        pose = cahvor.compute_initial_cylinder_pose(self.cam, self.sun)
        stations = io_pds.load_boundary_stations()
        mask_dict = masks.build_fit_mask(self.crop["u"], self.crop["v"], self.crop["lum_rad"], stations)
        param = fit.SceneParameterizer("perp_cylinder", pose, brdf="lambert", use_berm=False)
        # Perturb ground truth away from x0
        x_true = param.x0.copy()
        idx = {n: i for i, n in enumerate(param.names)}
        x_true[idx["r_near"]] = 0.0056
        x_true[idx["length"]] = 0.0240
        x_true[idx["albedo_obj"]] = 0.125
        x_true[idx["soil_h"]] = -0.0035
        x_true[idx["soil_tx"]] = 0.25

        body_t, reg_t, phot_t = param.unpack(x_true)
        crop_bounds = (self.crop["x0"], self.crop["x1"], self.crop["y0"], self.crop["y1"])
        rays_gt, _, _ = cahvor.build_supersampled_rays(*crop_bounds, self.cam, ss=4)
        gt_rad = photometry.render_forward_image(
            self.cam["C"],
            rays_gt,
            self.crop["height"],
            self.crop["width"],
            4,
            self.sun,
            body_t,
            reg_t,
            phot_t,
        )["radiance"]
        rng = np.random.default_rng(42)
        noisy = gt_rad + rng.normal(0.0, 0.003, size=gt_rad.shape)

        res = fit.fit_single_model(
            noisy,
            mask_dict["fit_mask"],
            self.cam,
            self.sun,
            crop_bounds,
            param,
            noise_sigma=0.003,
            ss_opt=2,
            ss_eval=4,
            max_nfev=60,
        )
        r_rec = res["params"]["r_near"]
        l_rec = res["params"]["length"]
        a_rec = res["params"]["albedo_obj"]
        print(
            f"\n[Self-Recovery] R: {r_rec*1e3:.3f} vs 5.600 mm | "
            f"L: {l_rec*1e3:.2f} vs 24.00 mm | albedo: {a_rec:.4f} vs 0.1250 | "
            f"RMS: {res['rms_rad']:.5f} | t={res['elapsed_s']:.1f}s"
        )
        self.assertAlmostEqual(r_rec * 1e3, 5.600, delta=0.15)
        self.assertAlmostEqual(l_rec * 1e3, 24.00, delta=0.80)
        self.assertAlmostEqual(a_rec, 0.125, delta=0.005)


if __name__ == "__main__":
    unittest.main()
