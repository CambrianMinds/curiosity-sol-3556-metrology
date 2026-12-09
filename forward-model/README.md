# Curiosity Sol 3556: Physics-Based 3D Forward Modeling

Supporting technical report, analytic 3D raytracer, Martian photometric inverse fitter, closed-loop boundary validator, RGB spectral analyzer, and zero-refit Mastcam-34 stereo projector accompanying [`../metrology/3556-metrology.pdf`](../metrology/3556-metrology.pdf).

## Compile & Verify

```bash
# Verify every numerical value in 3556-forward-model.tex against outputs/*.json
python verify_paper.py

# Verify, compile 3556-forward-model.tex (2 pdflatex passes), and clean aux files
python build.py

# Run all 6 unit & synthetic self-recovery tests
python -m unittest discover -s tests -v
```

## Full Pipeline Reproduction

All scripts run out of the box on a fresh clone using the bundled calibrated float64 radiance crops (`data/calibrated_crops.npz`, extracted verbatim from NASA PDS `3556MR1025170721700585C00_DRXX.IMG` [SHA-256 `45a3d5e5d32ed823...`], `3556ML1025170721006376C00_DRXX.IMG`, and `3556ML1025170731006377C00_DRXX.IMG`). If you have the full PDS `.IMG` files locally, you can optionally point `SOL3556_PDS_DIR` and `SOL3556_STEREO_DIR` to their directories.

```bash
python src/fit.py                    # Fit all 10 3D models to 3,828 valid DRXX pixels (~5 min)
python src/closed_loop_metrology.py  # Re-run frozen A/B/C/D extractors on synthetic renders
python src/rgb_spectral.py           # Joint 3-band RGB spectral reflectance test (H1 vs H0)
python src/stereo_project.py         # Zero-refit Mastcam-34 left-camera stereo projections
python src/rfar_scan.py              # Appendix A: R_far profile scan, polygon & autocorr checks
python src/soil_collar.py            # Appendix B: constant-diameter cylinder + localized soil collar
python src/make_paper_figures.py     # Export vector PDF figures into paper-figures/
python build.py                      # Verify & compile 3556-forward-model.pdf
```

## Directory Contents

- `3556-forward-model.tex` / `3556-forward-model.pdf`: Supporting technical paper source and compiled PDF.
- `verify_paper.py` / `build.py`: Automated numerical verification and two-pass `pdflatex` build scripts.
- `data/calibrated_crops.npz`: Self-contained calibrated Mastcam-100 right and Mastcam-34 left radiance crops.
- `src/`: Analytic CAHVOR raycaster (`cahvor.py`), 3D geometry primitives (`geometry.py`), Martian photometry & PSF renderer (`photometry.py`), deterministic ROI/pebble mask (`masks.py`), 2-stage TRF inverse fitter (`fit.py`), closed-loop metrology (`closed_loop_metrology.py`), 3-band RGB spectral fitter (`rgb_spectral.py`), stereo projector (`stereo_project.py`), Appendix A sensitivity scanner (`rfar_scan.py`), Appendix B localized soil-collar fitter (`soil_collar.py`), and figure exporters (`visualize.py`, `make_paper_figures.py`).
- `outputs/`: Frozen JSON fit/metrology/spectral/stereo/Appendix A (`rfar_scan_results.json`) / Appendix B (`soil_collar_results.json`) records, `renders.npz`, and PNG preview figures.
- `paper-figures/`: Vector PDF figures included by `3556-forward-model.tex` (including `rfar-profile.pdf` and `soil-collar.pdf`).
- `tests/test_forward_model.py`: Automated CAHVOR round-trip, analytic intersection, shadow conservation, benchmark, and synthetic self-recovery tests.
