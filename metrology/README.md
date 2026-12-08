# Curiosity Sol 3556: Quantitative Image Metrology

This is the standalone LaTeX publication package for the technical measurement report. It contains the compiled PDF, the editable TeX source, every figure and table required to rebuild the PDF, and the numerical exports used to prepare the report.

## Compile & Verify

The quickest way to verify all frozen metrics, compile `3556-metrology.tex` (two `pdflatex` passes), and clean LaTeX auxiliary files is:

```bash
python build.py
```

Or compile manually using a current TeX Live or MiKTeX installation with pdfLaTeX and the standard packages listed in the preamble of `3556-metrology.tex` (`geometry`, `needspace`, `lmodern`, `microtype`, `multicol`, `placeins`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tabularx`, `array`, `xcolor`, `fancyhdr`, `caption`, `hyperref`, `siunitx`):

```bash
pdflatex -interaction=nonstopmode -halt-on-error 3556-metrology.tex
pdflatex -interaction=nonstopmode -halt-on-error 3556-metrology.tex
```

Alternatively run `latexmk -pdf 3556-metrology.tex`. No internet access, Python, custom fonts or scientific software is required to compile the included source. The PDF is already compiled.

To run only the self-contained numerical and embedded-CSV verification suite:

```bash
python verify_revision.py
```

## Directory Contents & Optional Figure Regeneration

- `3556-metrology.tex` / `3556-metrology.pdf`: Main technical measurement report source and compiled PDF.
- `build.py`: Cross-platform helper script to verify metrics, run two `pdflatex` passes, and clean auxiliary files (`--clean` to only clean; `--no-verify` to skip verification).
- `verify_revision.py`: Self-contained verification of every numerical value in `3556-metrology.tex` against the bundled frozen records.
- `sol-revision-assets/`: Publication figure PDFs included by `3556-metrology.tex` (`object-map.pdf`, `joint.pdf`, `transfer.pdf`).
- `md-docs/sol_3556_physical_reconstruction_companion.md`: 3D body-model comparisons, left-camera stereo checks, and registered cast-shadow reconstruction notes.
- Supporting 3D forward-modeling paper: [`../forward-model/3556-forward-model.pdf`](../forward-model/3556-forward-model.pdf) (see [`../forward-model/README.md`](../forward-model/README.md)).
- `sources/`: Bundled local copies of frozen JSON/Markdown/PDF source and companion records (`step2_camera_geometry.json`, `step3_features.json`, `step9_joint_model.json`, `predictive-validation-results.json`, `stereo-check.json`, `measurement-scale-provenance.md`, `physical-reconstruction-companion.pdf`).
- `data/boundary-coordinates.csv`: 111 station records (35 A, 24 B, 26 C, 26 D), transcribed from the frozen extraction record at six decimal places. A is in the original unwrapped angular order. B uses retained-group indices 0–23 (original 8–31). C and D retain original station indices.
- `data/prediction-residuals.csv`: six-anchor, guarded-rear and guarded-joint signed residual vectors from the frozen results, rounded to 8–9 decimal places. Folds are numbered 1–5 in this export.
- `data/shadow-profile-85dn.csv`: 38 archived DRCL threshold-profile coordinates.
- `data/product-mapping.txt`: numerical summary of the separate December 2 camera-product extension report.
- `figures/native.png`: byte-identical archived 82 × 73 native-pixel display crop; Git blob SHA-1 `d3b04347b307d8f187d1867633353d0cfea27742`. The enlargement uses nearest-neighbour interpolation. The coordinate plot is deliberately separate rather than an unverified pixel overlay. Additional standalone plots (`coordinate-map.pdf`, `joint-geometry.pdf`, `rear-transfer.pdf`, `shadow-profile.pdf`) are also preserved in `figures/`.
- `make_figures.py`: creates the standalone `figures/` plots, print tables and residual/profile CSV exports; checks line, joint-fit and prediction RMS values against the frozen numerical results. To regenerate optionally, install Python 3.12 and `numpy`, `scipy`, `matplotlib`, `Pillow`; then run `python make_figures.py` before compiling. All generated inputs are already included.

## Source provenance and scope

The report is based on the frozen historic research archive at commit `ca6e3c2457dbfc34c3bf0984d5438e7171114a3c`, plus the separately supplied December 2 extension report for the camera-product map. The PDF contains direct links to the pinned source records, instrument references and original PDS product label and array. The original full PDS images, full-frame display, complete scientific execution environment and raw registration correspondences are not bundled; they are not needed to compile this publication. This is a measurement-report package, not a replacement for the original scientific archive. The source repository has not been modified.

The document deliberately contains measurements, definitions, extraction and fitting procedures, selected numerical prediction results and their source references. It does not identify the physical object or propose its origin. Model comparisons, exploratory approaches and research-development history remain outside the report. Fitted image-plane residuals are explicitly distinguished from coordinate localization errors and from physical equivalents.

Research and measurements: Justin Bogner/CambrianMinds. NASA/JPL-Caltech/MSSS source imagery. Original research documentation and figures CC BY 4.0; original research code MIT. See linked source records for provenance and license details.
