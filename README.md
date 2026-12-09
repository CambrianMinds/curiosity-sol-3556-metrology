# Curiosity Sol 3556: Quantitative Image Metrology & Physics-Based 3D Forward Modeling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24950324.svg)](https://doi.org/10.5281/zenodo.24950324)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-216B75.svg)
![License: CC BY 4.0 / MIT](https://img.shields.io/badge/license-CC%20BY%204.0%20%2F%20MIT-26343D.svg)

Self-contained, reproducible publication, data, and verification repository investigating a centimetre-scale rotational object imaged by NASA's Mars Science Laboratory *Curiosity* rover Mastcam-100 camera on **Sol 3556** (`3556MR1025170721700585C00_DRXX`, 7 August 2022, Paraitepuy Pass, Gale Crater) and independently corroborated in two Mastcam-34 left-camera stereo frames (`3556ML1025170721006376C00_DRXX` and `3556ML1025170731006377C00_DRXX`).

<p align="center">
  <img src="forward-model/outputs/figures/forward_model_comparison.png" alt="Observed DRXX radiance vs. 3D CAHVOR forward renders and residuals" width="96%" />
</p>

---

## Key Quantitative Results

| Measurement / Test | Result | Source |
| :--- | :--- | :--- |
| **Image-plane scale (stereo-verified range `3.957 m`)** | `0.293 mm/px` (`74 μrad/px`) | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **Near ellipse (Boundary A, 35 stations)** | `11.73 × 9.87 mm` (`b/a = 0.8411`), **`0.047 mm` (`0.162 px`) RMS** | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **Upper longitudinal edge (Boundary C, `10.66 mm`)** | Tilt `28.89°`, **`0.071 mm` (`0.242 px`) RMS** | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **Out-of-sample far-arc transfer (6 anchors → 18 withheld)** | **`0.061 mm` (`0.2084 px`) RMS** (`0.52%` of diameter) | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **Spatially guarded 5-fold far-arc block validation** | **`0.071 mm` (`0.2429 px`) RMS** (`0.61%` of diameter) | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **6-parameter joint cylindrical model (85 stations)** | **`0.111 mm` (`0.379 px`) RMS** | [`3556-metrology.pdf`](metrology/3556-metrology.pdf) |
| **3D CAHVOR photometric forward model (3,828 DRXX px)** | `RMS = 0.0107–0.0127`, **`ΔAIC = +13,783`** (`ΔAIC_eff = +3,221` PSF-adjusted; `+437–631` empirical-autocorr) vs. smooth ellipsoid | [`3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) |
| **Joint 3-band RGB spectral contrast (`H1` vs. `H0`)** | `Obj/Soil = [0.864, 1.000, 1.068]` (~19% less red), **`ΔAIC = +1,243–1,684`** (`ΔAIC_eff = +93–128` Bayer+PSF; `+15.2` empirical) | [`3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) |
| **Zero-shape-refit Mastcam-34 stereo projections** | **`r = 0.822–0.842`** (vs. `0.718–0.733` ellipsoid), parallax `|du| ≤ 0.75 px` | [`3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) |
| **Fixed-$R_{\mathrm{far}}$ taper scan & polygon bounds (Appendix A)** | Steep cones (`R_far ≤ 3.0 mm`) exceed observed `0.292 px` far-arc transfer even at zero noise; regular 4–8-gons excluded by `2.8×–10.3×` | [`3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) |
| **Constant-diameter cylinder + localized soil collar (Appendix B)** | `R = 5.99 mm`, `RMS = 0.01104` (beats flat frustum by `ΔAIC_eff = -98.6`), far-arc `0.139 px`, **#1 stereo** (`F1 r = 0.838`, `F2 r = 0.847`) | [`3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) |

---

## Publications

1. **Primary Technical Measurement Report** — [`metrology/3556-metrology.pdf`](metrology/3556-metrology.pdf) ([LaTeX source](metrology/3556-metrology.tex))  
   Sub-pixel boundary extraction (near arc A, far arc B, upper longitudinal boundary C), 6-parameter joint cylindrical modeling, out-of-sample 6-anchor and spatially guarded 5-fold block validation, and MSL PLACES site-level emplacement constraints.

2. **Supporting Forward-Modeling Technical Report** — [`forward-model/3556-forward-model.pdf`](forward-model/3556-forward-model.pdf) ([LaTeX source](forward-model/3556-forward-model.tex))  
   Exact Gennery CAHVOR raytracing (round-trip accuracy `1.03 × 10⁻⁷ px`), Martian BRDF photometry (Lommel–Seeliger, Oren–Nayar, Lambertian, Blinn–Phong), regolith burial, and Mastcam-100 PSF forward rendering across 10 competing 3D models, closed-loop A/B/C/D boundary re-extraction, joint 3-band RGB spectral modeling, zero-shape-refit Mastcam-34 stereo projections, **Appendix A** (fixed-$R_{\mathrm{far}}$ taper scan, analytic polygonal-facet bounds, and empirical residual autocorrelation sensitivity), and **Appendix B** (constant-diameter cylinder with a localized `4.59 mm` Gaussian soil collar).

---

## Repository Structure

```text
curiosity-sol-3556-metrology/
├── metrology/                # Primary metrology report, frozen CSV/JSON records, figures & verifier
├── forward-model/            # 3D CAHVOR raytracer, inverse fitter, closed-loop/RGB/stereo/R_far scripts,
│   ├── data/                 #   bundled calibrated DRXX crops (calibrated_crops.npz),
│   ├── outputs/              #   frozen JSON outputs, renders.npz & preview figures,
│   ├── paper-figures/        #   vector PDF figures for 3556-forward-model.tex,
│   └── tests/                #   automated unit & synthetic self-recovery tests
├── scripts/                  # Deep link/reference auditor & SHA-256 manifest verifier
├── ARCHIVE_MANIFEST.sha256   # Frozen SHA-256 integrity manifest (79 files)
├── CITATION.cff              # Machine-readable citation metadata (v1.2.0)
└── requirements.txt          # Python dependencies
```

See [`metrology/README.md`](metrology/README.md) and [`forward-model/README.md`](forward-model/README.md) for detailed component documentation.

---

## Quick Start & Independent Verification

All verification scripts and unit tests run out of the box on a fresh clone using the bundled calibrated DRXX radiance crops (`Python >= 3.10`):

```bash
pip install -r requirements.txt

# 1. Verify primary metrology report metrics & rebuild PDF (requires pdflatex)
python metrology/verify_revision.py
python metrology/build.py

# 2. Verify forward-modeling report metrics & rebuild PDF (requires pdflatex)
python forward-model/verify_paper.py
python forward-model/build.py

# 3. Run unit tests & synthetic self-recovery test
python -m unittest discover -s forward-model/tests -v

# 4. Run repository link, path & citation audit
python scripts/verify_links_and_refs.py

# 5. Verify frozen SHA-256 checksums
python scripts/freeze_archive.py --verify
```

---

## Citation & License

```bibtex
@techreport{bogner2026sol3556,
  author      = {Bogner, Justin},
  title       = {Geometric Uniformity and Physics-Based Forward Modeling of a Curiosity Mastcam Object, Sol 3556},
  institution = {CambrianMinds},
  year        = {2026},
  version     = {1.2.0},
  doi         = {10.5281/zenodo.24950324},
  url         = {https://github.com/CambrianMinds/curiosity-sol-3556-metrology}
}
```

- **NASA/JPL-Caltech/MSSS PDS Imagery:** Calibrated MSL Mastcam RDR products (`3556MR1025170721700585C00_DRXX`, `3556ML1025170721006376C00_DRXX`, `3556ML1025170731006377C00_DRXX`) via the PDS Geosciences Node.
- **Historic Metrology Baseline:** Derived from frozen research archive commit `ca6e3c2457db` (all cited source records bundled under `metrology/sources/` and `metrology/data/`).
- **License:** Documentation, reports, figures, and derived data are licensed under **CC BY 4.0**; Python source code and verification scripts are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
