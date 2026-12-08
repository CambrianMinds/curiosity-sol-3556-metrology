"""Freeze and verify the Curiosity Sol 3556 archival manifest and release bundle.

Usage:
    python scripts/freeze_archive.py --write      # verify & write ARCHIVE_MANIFEST.sha256
    python scripts/freeze_archive.py --verify     # verify files against ARCHIVE_MANIFEST.sha256
    python scripts/freeze_archive.py --package    # verify & build deterministic zip in dist/
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "ARCHIVE_MANIFEST.sha256"
CITATION_CFF = ROOT / "CITATION.cff"
DIST_DIR = ROOT / "dist"

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "dist",
}
EXCLUDED_FILES = {
    "ARCHIVE_MANIFEST.sha256",
    ".DS_Store",
    "Thumbs.db",
}
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".aux",
    ".log",
    ".out",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".toc",
    ".bbl",
    ".blg",
}

DETERMINISTIC_ZIP_TIME = (2026, 12, 7, 0, 0, 0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_archivable_files() -> list[Path]:
    files: list[Path] = []
    if (ROOT / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        )
        candidates = [
            ROOT / rel
            for rel in proc.stdout.decode("utf-8").split("\0")
            if rel
        ]
    else:
        candidates = list(ROOT.rglob("*"))

    for p in candidates:
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        if rel_posix in EXCLUDED_FILES or p.name in EXCLUDED_FILES:
            continue
        if p.suffix in EXCLUDED_SUFFIXES:
            continue
        files.append(p)
    files.sort(key=lambda p: p.relative_to(ROOT).as_posix())
    return files


def run_verifiers(run_tests: bool = False) -> None:
    cmds = [
        [sys.executable, "metrology/verify_revision.py"],
        [sys.executable, "forward-model/verify_paper.py"],
        [sys.executable, "scripts/verify_links_and_refs.py"],
    ]
    if run_tests:
        cmds.append([sys.executable, "-m", "unittest", "discover", "-s", "forward-model/tests", "-v"])
    for cmd in cmds:
        print(f"==> Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            sys.exit(proc.returncode)


def write_manifest() -> int:
    files = collect_archivable_files()
    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MANIFEST_PATH.relative_to(ROOT)} ({len(lines)} files).")
    return len(lines)


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: Missing {MANIFEST_PATH}", file=sys.stderr)
        sys.exit(1)

    expected: dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel_path = line.split("  ", 1)
        expected[rel_path] = digest

    actual_files = {p.relative_to(ROOT).as_posix(): p for p in collect_archivable_files()}

    missing = sorted(set(expected) - set(actual_files))
    extra = sorted(set(actual_files) - set(expected))
    mismatched: list[str] = []

    for rel_path, expected_hash in sorted(expected.items()):
        p = actual_files.get(rel_path)
        if p is None:
            continue
        actual_hash = sha256_file(p)
        if actual_hash != expected_hash:
            mismatched.append(rel_path)

    if missing or extra or mismatched:
        if missing:
            print("MISSING FILES:", *missing, sep="\n  ", file=sys.stderr)
        if extra:
            print("UNTRACKED/EXTRA FILES:", *extra, sep="\n  ", file=sys.stderr)
        if mismatched:
            print("CHECKSUM MISMATCH:", *mismatched, sep="\n  ", file=sys.stderr)
        sys.exit(1)

    print(f"ARCHIVE MANIFEST VERIFIED ({len(expected)} files matched SHA-256).")
    return len(expected)


def _read_version() -> str:
    if CITATION_CFF.is_file():
        m = re.search(r'^version:\s*["\']?([^"\'\s]+)["\']?', CITATION_CFF.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    return "1.0.0"


def build_package(version_override: str | None = None) -> Path:
    version = version_override or _read_version()
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DIST_DIR / f"curiosity-sol-3556-metrology-v{version}.zip"
    root_prefix = f"curiosity-sol-3556-metrology-v{version}"

    files = collect_archivable_files()
    if MANIFEST_PATH.is_file():
        files = sorted(files + [MANIFEST_PATH], key=lambda p: p.relative_to(ROOT).as_posix())

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            rel_posix = p.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(f"{root_prefix}/{rel_posix}", date_time=DETERMINISTIC_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())

    digest = sha256_file(zip_path)
    print(f"Packaged {zip_path.relative_to(ROOT)} ({zip_path.stat().st_size:,} bytes, sha256={digest[:16]}...).")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze, verify, and package the Curiosity Sol 3556 archive.")
    parser.add_argument("--write", action="store_true", help="Write ARCHIVE_MANIFEST.sha256.")
    parser.add_argument("--verify", action="store_true", help="Verify files against ARCHIVE_MANIFEST.sha256.")
    parser.add_argument("--package", action="store_true", help="Build deterministic release zip in dist/.")
    parser.add_argument("--skip-checks", action="store_true", help="Skip verification scripts when writing.")
    parser.add_argument("--run-tests", action="store_true", help="Also run forward-model unit tests.")
    parser.add_argument("--version", type=str, default=None, help="Override version string for packaging.")
    args = parser.parse_args()

    if not (args.write or args.verify or args.package):
        args.verify = True

    if args.write:
        write_manifest()
        if not args.skip_checks:
            run_verifiers(run_tests=args.run_tests)

    if args.verify:
        verify_manifest()

    if args.package:
        verify_manifest()
        build_package(version_override=args.version)


if __name__ == "__main__":
    main()
