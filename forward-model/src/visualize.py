"""Generate diagnostic comparison figures for the Sol 3556 forward-modeling study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import io_pds


def generate_figures(out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads((out_dir / "fit_results.json").read_text(encoding="utf-8"))
    data = np.load(out_dir / "renders.npz")
    obs = data["observed"]
    fit_mask = data["fit_mask"]
    pebble_mask = data["pebble_mask"]
    try:
        stations = io_pds.load_boundary_stations()
    except FileNotFoundError:
        stations = {}

    x0, x1 = io_pds.DEFAULT_CROP_X0, io_pds.DEFAULT_CROP_X1
    y0, y1 = io_pds.DEFAULT_CROP_Y0, io_pds.DEFAULT_CROP_Y1
    extent = [x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5]

    # Pick key showcase models
    showcase = [
        ("perp_cylinder_flat_lommel", "Perp. Cylinder (Flat Soil, LS)"),
        ("perp_cylinder_berm_lommel", "Perp. Cylinder (Berm Soil, LS)"),
        ("oblique_cylinder_flat_lommel", "Oblique Cylinder (Flat Soil, LS)"),
        ("perp_frustum_flat_lommel", "Perp. Frustum (Flat Soil, LS)"),
        ("hollow_cylinder_flat_lommel", "Hollow Cylinder (Flat Soil, LS)"),
        ("ellipsoid_flat_lommel", "Ellipsoid Rock Control (Flat Soil)"),
    ]
    showcase = [(k, t) for k, t in showcase if k in results]

    # Figure 1: 6-row Observed vs Forward Render vs Signed Residual
    fig, axes = plt.subplots(len(showcase), 3, figsize=(11.5, 2.7 * len(showcase)), constrained_layout=True)
    vmin, vmax = 0.0, float(np.percentile(obs, 99.5))
    rv = 0.030

    for row, (key, title) in enumerate(showcase):
        pred = data[key]
        resid = (pred - obs) * fit_mask
        r_info = results[key]

        ax0, ax1, ax2 = axes[row]
        ax0.imshow(obs, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        if row == 0:
            ax0.set_title("Observed DRXX Radiance", fontsize=10, fontweight="bold")
        ax0.set_ylabel(f"{title}\nRMS={r_info['rms_rad']:.4f}\nAIC={r_info['aic']:.0f}", fontsize=8)
        for fam, col in (("A", "#00e5ff"), ("B", "#ffea00"), ("C", "#76ff03"), ("D", "#ff5252")):
            if fam in stations:
                pts = stations[fam]
                ax0.plot(pts[:, 0], pts[:, 1], ".", color=col, ms=2.2, alpha=0.85)

        ax1.imshow(pred, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
        if row == 0:
            ax1.set_title("Forward Model Render (6x6 + PSF)", fontsize=10, fontweight="bold")
        b = r_info["body_dict"]
        ax1.text(
            x0 + 2,
            y1 - 4,
            f"R={b['r_near_mm']:.2f}->{b['r_far_mm']:.2f} mm, L={b['length_mm']:.1f} mm",
            color="yellow",
            fontsize=7.5,
            bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"),
        )

        im2 = ax2.imshow(resid, cmap="RdBu_r", vmin=-rv, vmax=rv, extent=extent, interpolation="nearest")
        if row == 0:
            ax2.set_title("Signed Residual (Model - Obs, ROI)", fontsize=10, fontweight="bold")
        # Contour the fit mask boundary
        ax2.contour(
            np.arange(x0, x1),
            np.arange(y0, y1),
            fit_mask.astype(float),
            levels=[0.5],
            colors="lime",
            linewidths=0.7,
        )

        for ax in (ax0, ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.colorbar(im2, ax=axes[:, 2], shrink=0.6, label="Radiance Residual (W m$^{-2}$ sr$^{-1}$ nm$^{-1}$)")
    fig.savefig(fig_dir / "forward_model_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 2: Model AIC / Radiance RMS Bar Chart
    sorted_items = sorted(results.items(), key=lambda kv: kv[1]["aic"])
    labels = [k for k, _ in sorted_items]
    aics = [v["aic"] for _, v in sorted_items]
    min_aic = min(aics)
    daics = [a - min_aic for a in aics]
    rmss = [v["rms_rad"] for _, v in sorted_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    y_pos = np.arange(len(labels))
    colors = ["#d32f2f" if "ellipsoid" in l else ("#1976d2" if "cylinder" in l else "#388e3c") for l in labels]

    ax1.barh(y_pos, rmss, color=colors, alpha=0.85)
    ax1.axvline(0.00778, color="black", linestyle="--", lw=1.1, label="Soil noise $\\sigma = 0.00778$")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Pixel Radiance RMS (W m$^{-2}$ sr$^{-1}$ nm$^{-1}$)")
    ax1.set_title(f"DRXX Radiance Fit RMS ({int(fit_mask.sum()):,} ROI pixels)")
    ax1.legend(fontsize=8)

    ax2.barh(y_pos, daics, color=colors, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("$\\Delta$AIC relative to best model")
    ax2.set_title("Model Selection ($\\Delta$AIC; Blue=Cyl, Green=Frustum, Red=Ellipsoid)", fontsize=9.5)
    ax2.set_xlim(0, max(daics) * 1.18)
    for i, da in enumerate(daics):
        ax2.text(da + max(daics) * 0.01, i, f"+{da:.0f}", va="center", fontsize=8)

    fig.savefig(fig_dir / "model_comparison_metrics.png", dpi=180)
    plt.close(fig)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    generate_figures(Path(__file__).resolve().parents[1] / "outputs")
