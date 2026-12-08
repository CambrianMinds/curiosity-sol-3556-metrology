"""Verify frozen metrics, compile 3556-metrology.tex (2 passes), and clean LaTeX aux files.

Usage:
    python build.py            # verify, compile 2 passes, clean aux files
    python build.py --clean    # only clean LaTeX auxiliary files
    python build.py --no-verify  # skip verify_revision.py before compiling
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TEX_FILE = "3556-metrology.tex"
AUX_FILES = (
    "3556-metrology.aux",
    "3556-metrology.log",
    "3556-metrology.out",
    "3556-metrology.fls",
    "3556-metrology.fdb_latexmk",
    "3556-metrology.synctex.gz",
    "texput.log",
)


def clean_aux() -> list[str]:
    removed = []
    for name in AUX_FILES:
        target = ROOT / name
        if target.is_file():
            target.unlink()
            removed.append(name)
    return removed


def run_step(cmd: list[str], label: str) -> None:
    print(f"==> {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify Curiosity Sol 3556 metrology PDF.")
    parser.add_argument("--clean", action="store_true", help="Only remove LaTeX auxiliary files.")
    parser.add_argument("--no-verify", action="store_true", help="Skip verify_revision.py.")
    args = parser.parse_args()

    if args.clean:
        removed = clean_aux()
        print("Cleaned:", ", ".join(removed) if removed else "(nothing to clean)")
        return

    if not args.no_verify:
        run_step([sys.executable, "verify_revision.py"], "Verify metrics & handoff CSVs")

    for pass_num in (1, 2):
        run_step(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", TEX_FILE],
            f"pdflatex pass {pass_num}/2",
        )

    removed = clean_aux()
    print("Cleaned aux files:", ", ".join(removed) if removed else "(none)")
    pdf = ROOT / "3556-metrology.pdf"
    print(f"Build complete: {pdf} ({pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
