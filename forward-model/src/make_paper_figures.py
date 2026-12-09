"""Generate publication-quality vector PDF figures for 3556-forward-model.tex.

Matches the exact typography and color palette (#26343D ink, #216B75 accent)
of metrology/3556-metrology.tex, writing vector PDFs into forward-model/paper-figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scipy.ndimage import shift as nd_shift

import cahvor
import fit
import io_pds
import photometry
import rgb_spectral
import stereo_project

INK = "#26343D"
ACCENT = "#216B75"
RULE = "#B8C5C8"
RUST = "#B54A2A"
FRUSTUM_COL = "#2E7D5B"
CTRL_COL = "#A63A3A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_radiance_and_selection(out_dir: Path, fig_dir: Path) -> None:
    results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    data = np.load(out_dir / "renders.npz")
    obs = data["observed"]
    fit_mask = data["fit_mask"]
    stations = io_pds.load_boundary_stations()

    x0, x1 = io_pds.DEFAULT_CROP_X0, io_pds.DEFAULT_CROP_X1
    y0, y1 = io_pds.DEFAULT_CROP_Y0, io_pds.DEFAULT_CROP_Y1
    extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]

    showcase = [
        ("perp_frustum_berm_lommel", "Frustum (Berm, LS)"),
        ("perp_frustum_flat_lommel", "Frustum (Flat, LS)"),
        ("oblique_cylinder_flat_lommel", "Oblique Cyl. (Flat, LS)"),
        ("perp_cylinder_flat_lommel", "Perp. Cyl. (Flat, LS)"),
        ("hollow_cylinder_flat_lommel", "Hollow Cyl. (Flat, LS)"),
        ("ellipsoid_flat_lommel", "Ellipsoid Control"),
    ]

    # Figure 1: 6-row Observed vs Render vs Residual
    fig, axes = plt.subplots(len(showcase), 3, figsize=(6.95, 8.6), constrained_layout=True)
    vmin, vmax = 0.0, float(np.percentile(obs, 99.5))
    rv = 0.030

    for row, (key, title) in enumerate(showcase):
        pred = data[key]
        resid = (pred - obs) * fit_mask
        r_info = results[key]
        b = r_info["body_dict"]

        ax0, ax1, ax2 = axes[row]
        ax0.imshow(obs, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        if row == 0:
            ax0.set_title("Observed DRXX (A/B/C/D)", fontsize=8.5, fontweight="bold")
            for fam, col in (("A", "#00e5ff"), ("B", "#ffea00"), ("C", "#76ff03"), ("D", "#ff5252")):
                pts = stations[fam]
                ax0.plot(pts[:, 0], pts[:, 1], ".", color=col, ms=1.8, alpha=0.9)
        ax0.set_ylabel(
            f"{title}\nRMS={r_info['rms_rad']:.4f}\nAIC={r_info['aic']:.0f}",
            fontsize=7.3,
        )

        ax1.imshow(pred, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        if row == 0:
            ax1.set_title("Forward Render (6×6 + PSF)", fontsize=8.5, fontweight="bold")
        ax1.text(
            x0 + 2,
            y1 - 3.5,
            f"R={b['r_near_mm']:.2f}→{b['r_far_mm']:.2f} mm, L={b['length_mm']:.1f} mm",
            color="#FFF59D",
            fontsize=6.4,
            bbox=dict(facecolor="black", alpha=0.58, pad=1.2, edgecolor="none"),
        )

        im2 = ax2.imshow(resid, cmap="RdBu_r", vmin=-rv, vmax=rv, extent=extent, interpolation="nearest")
        if row == 0:
            ax2.set_title("Signed Residual (Model − Obs)", fontsize=8.5, fontweight="bold")
        ax2.contour(
            np.arange(x0, x1),
            np.arange(y0, y1),
            fit_mask.astype(float),
            levels=[0.5],
            colors="#2E7D32",
            linewidths=0.55,
        )

        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])

    cbar = fig.colorbar(im2, ax=axes[:, 2], shrink=0.55, pad=0.02)
    cbar.set_label("Radiance residual (W m$^{-2}$ sr$^{-1}$ nm$^{-1}$)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(fig_dir / "radiance-comparison.pdf")
    plt.close(fig)

    # Figure 2: Model Selection (RMS & Delta AIC)
    sorted_items = sorted(results.items(), key=lambda kv: kv[1]["aic"])
    labels = [k.replace("_", " ") for k, _ in sorted_items]
    aics = [v["aic"] for _, v in sorted_items]
    min_aic = min(aics)
    daics = [a - min_aic for a in aics]
    rmss = [v["rms_rad"] for _, v in sorted_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.95, 3.20), gridspec_kw={"wspace": 0.10}, constrained_layout=True)
    y_pos = np.arange(len(labels))
    colors = [
        CTRL_COL if "ellipsoid" in k else (FRUSTUM_COL if "frustum" in k else ACCENT)
        for k, _ in sorted_items
    ]

    ax1.barh(y_pos, rmss, color=colors, alpha=0.88, height=0.68)
    ax1.axvline(0.00778, color=INK, linestyle="--", lw=0.95)
    ax1.text(0.00805, 0.35, "Soil noise $\\sigma = 0.00778$", fontsize=6.8, color=INK, va="top")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(rmss) * 1.12)
    ax1.set_xlabel("Pixel radiance RMS (W m$^{-2}$ sr$^{-1}$ nm$^{-1}$)", fontsize=7.6)
    ax1.set_title(f"DRXX radiance RMS ({int(fit_mask.sum()):,} px)", fontsize=8.3, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y_pos, daics, color=colors, alpha=0.88, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("$\\Delta$AIC relative to best model", fontsize=7.6)
    ax2.set_title("Model ranking ($\\Delta$AIC)", fontsize=8.3, fontweight="bold")
    ax2.set_xlim(0, max(daics) * 1.28)
    for i, da in enumerate(daics):
        ax2.text(da + max(daics) * 0.015, i, f"+{da:,.0f}", va="center", fontsize=6.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(fig_dir / "model-selection.pdf")
    plt.close(fig)


def make_rgb_spectral(out_dir: Path, fig_dir: Path) -> None:
    fit_results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "rgb_spectral_results.json").read_text(encoding="utf-8"))
    crop = io_pds.load_drxx_crop()
    geom = io_pds.load_camera_geometry()
    stations = io_pds.load_boundary_stations()
    fit_mask = rgb_spectral.masks.build_fit_mask(
        crop["u"], crop["v"], crop["lum_rad"], stations, rad_rgb=crop["rad_rgb"]
    )["fit_mask"]

    cam = geom["camera"]
    sun = geom["sun_dir"]
    init_pose = cahvor.compute_initial_cylinder_pose(cam, sun)
    rays_eval, _, _ = cahvor.build_supersampled_rays(crop["x0"], crop["x1"], crop["y0"], crop["y1"], cam, ss=6)

    best_fru = "perp_frustum_berm_lommel"
    best_cyl = "perp_cylinder_flat_lommel"
    pred_rgbs = {}
    for key in (best_fru, best_cyl):
        r = fit_results[key]
        param = fit.SceneParameterizer(r["kind"], init_pose, r["brdf"], r["use_berm"])
        body, reg, phot = param.unpack(np.asarray(r["x_opt"], dtype=np.float64))
        basis = rgb_spectral.compute_basis_maps(cam["C"], rays_eval, crop["height"], crop["width"], 6, sun, body, reg, phot)
        h1 = summary[key]["h1_independent_rgb"]
        ro, rs, fs = h1["albedo_obj_rgb"], h1["albedo_soil_rgb"], h1["sky_frac_rgb"]
        pred = np.zeros_like(crop["rad_rgb"])
        for c in range(3):
            pred[:, :, c] = ro[c] * (basis["obj_dir"] + fs[c] * basis["obj_sky"]) + rs[c] * (
                basis["soil_dir"] + fs[c] * basis["soil_sky"]
            )
        pred_rgbs[key] = pred

    obs_rgb = crop["rad_rgb"]
    scale = np.percentile(obs_rgb, 99.5, axis=(0, 1))
    obs_disp = np.clip(obs_rgb / scale[None, None, :], 0.0, 1.0) ** (1.0 / 1.4)
    extent = [crop["x0"] - 0.5, crop["x1"] - 0.5, crop["y1"] - 0.5, crop["y0"] - 0.5]

    fig = plt.figure(figsize=(6.95, 4.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(obs_disp, extent=extent, interpolation="nearest")
    ax0.set_title("Observed DRXX RGB", fontsize=8.0, fontweight="bold")
    ax0.set_xticks([]); ax0.set_yticks([])

    for col_i, (key, title) in enumerate([(best_fru, "Frustum RGB Render"), (best_cyl, "Cylinder RGB Render")], start=1):
        ax = fig.add_subplot(gs[0, col_i])
        disp = np.clip(pred_rgbs[key] / scale[None, None, :], 0.0, 1.0) ** (1.0 / 1.4)
        ax.imshow(disp, extent=extent, interpolation="nearest")
        ax.set_title(title, fontsize=8.0, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    ax_sp = fig.add_subplot(gs[0, 3])
    h1_f = summary[best_fru]["h1_independent_rgb"]
    h1_c = summary[best_cyl]["h1_independent_rgb"]
    wl = np.array([640, 554, 495])
    obj_f = np.array(h1_f["albedo_obj_rgb"])
    soil_f = np.array(h1_f["albedo_soil_rgb"])
    obj_c = np.array(h1_c["albedo_obj_rgb"])
    ax_sp.plot(wl, obj_f / obj_f[1], "o-", color=FRUSTUM_COL, lw=1.6, ms=4, label="Object (Frust.)")
    ax_sp.plot(wl, obj_c / obj_c[1], "s--", color=ACCENT, lw=1.4, ms=3.5, label="Object (Cyl.)")
    ax_sp.plot(wl, soil_f / soil_f[1], "^-", color=RUST, lw=1.6, ms=4, label="Regolith")
    ax_sp.set_xticks([495, 554, 640])
    ax_sp.set_xticklabels(["B", "G", "R"], fontsize=7.5)
    ax_sp.set_ylabel("Rel. rad. factor (G=1)", fontsize=7.2)
    ax_sp.set_title("Object vs. Soil Spectrum", fontsize=8.0, fontweight="bold")
    ax_sp.grid(True, alpha=0.25)
    ax_sp.legend(fontsize=6.3, frameon=False, loc="upper left")
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)

    for b_idx, b_name in enumerate(["Red (640 nm)", "Green (554 nm)", "Blue (495 nm)"]):
        ax = fig.add_subplot(gs[1, b_idx])
        resid_b = (pred_rgbs[best_fru][:, :, b_idx] - obs_rgb[:, :, b_idx]) * fit_mask
        ax.imshow(resid_b, cmap="RdBu_r", vmin=-0.03, vmax=0.03, extent=extent, interpolation="nearest")
        ax.set_title(f"{b_name}\nRMS={h1_f['band_rms_rad'][b_idx]:.4f}", fontsize=7.6)
        ax.set_xticks([]); ax.set_yticks([])

    ax_sky = fig.add_subplot(gs[1, 3])
    x_b = np.arange(3)
    ax_sky.bar(x_b - 0.17, h1_f["sky_frac_rgb"], width=0.32, color=FRUSTUM_COL, alpha=0.88, label="Frust.")
    ax_sky.bar(x_b + 0.17, h1_c["sky_frac_rgb"], width=0.32, color=ACCENT, alpha=0.88, label="Cyl.")
    ax_sky.set_xticks(x_b)
    ax_sky.set_xticklabels(["R", "G", "B"], fontsize=7.5)
    ax_sky.set_ylabel("Skylight $f_{\\mathrm{sky}}$", fontsize=7.2)
    ax_sky.set_title("Skylight Chromaticity", fontsize=8.0, fontweight="bold")
    ax_sky.grid(True, axis="y", alpha=0.25)
    ax_sky.legend(fontsize=6.3, frameon=False)
    ax_sky.spines["top"].set_visible(False)
    ax_sky.spines["right"].set_visible(False)

    fig.savefig(fig_dir / "rgb-spectral.pdf")
    plt.close(fig)


def make_stereo_figure(out_dir: Path, fig_dir: Path) -> None:
    fit_results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    stereo_res = json.loads((out_dir / "stereo_projection_results.json").read_text(encoding="utf-8"))
    stereo_meta = json.loads((io_pds.CURIOSITY_DIR / "sources" / "stereo-check.json").read_text(encoding="utf-8"))
    geom_right = io_pds.load_camera_geometry()
    sun = geom_right["sun_dir"]
    init_pose = cahvor.compute_initial_cylinder_pose(geom_right["camera"], sun)

    show_keys = [
        ("perp_frustum_flat_lommel", "Frustum (Flat, LS)"),
        ("perp_cylinder_flat_lommel", "Cylinder (Flat, LS)"),
        ("ellipsoid_flat_lommel", "Ellipsoid Control"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(6.95, 3.65), constrained_layout=True)

    for row, pair in enumerate(stereo_meta["pairs"]):
        prod = pair["product"]
        cam_l = {k: np.asarray(v, dtype=np.float64) if isinstance(v, list) else v for k, v in pair["camera"].items()}
        x0, x1, y0, y1 = stereo_res[prod]["crop_bounds"]
        _, obs_crop = stereo_project.load_left_crop(prod, x0, x1, y0, y1, int(cam_l["width"]), int(cam_l["height"]))
        extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]
        vmin, vmax = 0.0, float(np.percentile(obs_crop, 99.5))

        rays_l, _, _ = cahvor.build_supersampled_rays(x0, x1, y0, y1, cam_l, ss=6)

        ax0 = axes[row, 0]
        ax0.imshow(obs_crop, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        ax0.set_title(f"Observed M34\n{prod[-11:]}", fontsize=7.8, fontweight="bold")
        ax0.set_ylabel(f"Frame {row+1} (B={pair['baseline_m']:.3f} m)", fontsize=7.5, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        for col, (key, title) in enumerate(show_keys, start=1):
            r = fit_results[key]
            param = fit.SceneParameterizer(r["kind"], init_pose, r["brdf"], r["use_berm"])
            body, reg, phot = param.unpack(np.asarray(r["x_opt"], dtype=np.float64))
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
                cam_l["C"], rays_l, y1 - y0, x1 - x0, 6, sun, body, reg, phot_l
            )["radiance"]
            st = stereo_res[prod]["models"][key]
            pred_aligned = nd_shift(
                pred_l, shift=(st["best_dv_px"], st["best_du_px"]), order=1, mode="nearest"
            )
            ax = axes[row, col]
            ax.imshow(pred_aligned, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
            ax.set_title(
                f"{title}\nr={st['r_aligned']:.3f}, RMS={st['rms_aligned']:.4f}",
                fontsize=7.3,
            )
            ax.set_xticks([]); ax.set_yticks([])

    fig.savefig(fig_dir / "stereo-projection.pdf")
    plt.close(fig)


def make_rfar_profile(out_dir: Path, fig_dir: Path) -> None:
    """Appendix A figure: fixed-R_far profile scan (radiance dAIC_eff vs closed-loop far-arc transfer)."""
    rfar_path = out_dir / "rfar_scan_results.json"
    if not rfar_path.is_file():
        return
    payload = json.loads(rfar_path.read_text(encoding="utf-8"))
    rows = payload["rfar_scan"]

    rfar = np.array([r["r_far_mm"] for r in rows], dtype=float)
    daic_eff = np.array([r["delta_aic_eff"] for r in rows], dtype=float)
    b_6anc = np.array([r["far_6anchor_test_rms_px"] for r in rows], dtype=float)
    b_over_a = np.array([r["near_b_over_a"] for r in rows], dtype=float)
    f2_r = np.array([r["stereo_f2_r"] for r in rows], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.55), constrained_layout=True)

    # Left panel: Noiseless closed-loop far-arc transfer vs observed noisy DRXX ceiling (0.292 px)
    ax1.axhspan(0.292, 0.52, color=CTRL_COL, alpha=0.10, zorder=0)
    ax1.axhline(0.292, color=CTRL_COL, ls="--", lw=1.1, label="Observed noisy DRXX (0.292 px)")
    ax1.plot(rfar, b_6anc, "o-", color=ACCENT, lw=1.8, ms=4.5, label="Noiseless render (6-anchor B)")
    ax1.set_xlabel(r"Fixed far radius $R_{\mathrm{far}}$ (mm)", fontsize=8.2)
    ax1.set_ylabel("Closed-loop far-arc RMS (px)", fontsize=8.2)
    ax1.set_title("Far-Arc Curvature Transfer (Noiseless)", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(2.3, 6.2)
    ax1.set_ylim(0.05, 0.50)
    ax1.grid(True, color=RULE, alpha=0.5, lw=0.6)
    ax1.legend(fontsize=6.8, loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Flat-soil radiance dAIC_eff and near-ellipse b/a
    ln1 = ax2.plot(rfar, daic_eff, "s-", color=FRUSTUM_COL, lw=1.8, ms=4.5, label=r"Radiance $\Delta\mathrm{AIC}_{\mathrm{eff}}$ (flat soil)")
    ax2.set_xlabel(r"Fixed far radius $R_{\mathrm{far}}$ (mm)", fontsize=8.2)
    ax2.set_ylabel(r"$\Delta\mathrm{AIC}_{\mathrm{eff}}$ (vs. $R_{\mathrm{far}}=2.5$ mm)", color=FRUSTUM_COL, fontsize=8.0)
    ax2.tick_params(axis="y", labelcolor=FRUSTUM_COL)
    ax2.set_xlim(2.3, 6.2)
    ax2.set_ylim(-25, 540)
    ax2.grid(True, color=RULE, alpha=0.5, lw=0.6)
    ax2.spines["top"].set_visible(False)

    ax2b = ax2.twinx()
    ln2 = ax2b.plot(rfar, b_over_a, "^--", color=RUST, lw=1.4, ms=4.2, label="Closed-loop near $b/a$")
    ax2b.axhline(0.8407, color=RUST, ls=":", lw=1.0, alpha=0.75)
    ax2b.set_ylabel("Near-ellipse $b/a$ (obs. 0.841)", color=RUST, fontsize=8.0)
    ax2b.tick_params(axis="y", labelcolor=RUST)
    ax2b.set_ylim(0.65, 0.90)
    ax2b.spines["top"].set_visible(False)

    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax2.legend(lns, labs, fontsize=6.6, loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    ax2.set_title(r"Flat-Soil Radiance vs. Near-End Tilt", fontsize=8.5, fontweight="bold")

    fig.savefig(fig_dir / "rfar-profile.pdf")
    plt.close(fig)


def main() -> None:
    configure_style()
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "outputs"
    fig_dir = root / "paper-figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_radiance_and_selection(out_dir, fig_dir)
    make_rgb_spectral(out_dir, fig_dir)
    make_stereo_figure(out_dir, fig_dir)
    make_rfar_profile(out_dir, fig_dir)
    print(f"Generated 5 vector PDF figures in {fig_dir}")


if __name__ == "__main__":
    main()
