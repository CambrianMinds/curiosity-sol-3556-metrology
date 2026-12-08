"""Deep link, path, LaTeX citation, and external URL auditor for curiosity-sol-3556-metrology.

Usage:
    python scripts/verify_links_and_refs.py [--skip-http]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def iter_tracked_text_files() -> list[Path]:
    exts = {".md", ".tex", ".py"}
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
        extra_md = ROOT / "metrology" / "md-docs"
        if extra_md.is_dir():
            for p_md in extra_md.rglob("*.md"):
                if p_md not in candidates:
                    candidates.append(p_md)
    else:
        candidates = list(ROOT.rglob("*"))

    files = []
    for p in candidates:
        if not p.is_file() or p.suffix not in exts:
            continue
        if ".git" in p.parts or "__pycache__" in p.parts or ".venv" in p.parts:
            continue
        files.append(p)
    return sorted(files)


def check_paths_and_stale_refs(files: list[Path]) -> list[str]:
    errors = []
    win_drive_re = re.compile(r"(?<![A-Za-z0-9_])[CD]:\\")
    stale_curiosity_re = re.compile(r"(?<![A-Za-z0-9_-])curiosity/")
    for p in files:
        if p.name == "verify_links_and_refs.py":
            continue
        rel = p.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if win_drive_re.search(line):
                errors.append(f"[HARDCODED WIN PATH] {rel}:{lineno}: {line.strip()[:100]}")
            if stale_curiosity_re.search(line) and "msl-curiosity/" not in line:
                errors.append(f"[STALE curiosity/ REF] {rel}:{lineno}: {line.strip()[:100]}")
    return errors


def check_markdown_links(files: list[Path]) -> list[str]:
    errors = []
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for p in files:
        if p.suffix != ".md":
            continue
        rel = p.relative_to(ROOT).as_posix()
        text = p.read_text(encoding="utf-8")
        for match in link_re.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_no_frag = target.split("#", 1)[0]
            resolved = (p.parent / target_no_frag).resolve()
            if not resolved.exists():
                errors.append(f"[BROKEN MD LINK] {rel} -> {target}")
    return errors


def check_latex_figures_and_citations() -> list[str]:
    errors = []
    papers = [
        (ROOT / "metrology" / "3556-metrology.tex", ROOT / "metrology" / "sol-revision-assets"),
        (ROOT / "forward-model" / "3556-forward-model.tex", ROOT / "forward-model" / "paper-figures"),
    ]
    for tex_path, fig_dir in papers:
        text = tex_path.read_text(encoding="utf-8")
        rel = tex_path.relative_to(ROOT).as_posix()

        # Check \paperfig{width}{name}
        for fig_name in re.findall(r"\\paperfig\{[^}]+\}\{([^}]+)\}", text):
            fig_file = fig_dir / f"{fig_name}.pdf"
            if not fig_file.is_file():
                errors.append(f"[MISSING TEX FIGURE] {rel} -> {fig_file}")

        # Count numbered references inside \begin{multicols}{2}...\end{multicols}
        ref_block = re.search(r"\\begin\{multicols\}\{2\}(.*?)\\end\{multicols\}", text, flags=re.S)
        if not ref_block:
            errors.append(f"[NO REF BLOCK] {rel}")
            continue
        n_refs = len(re.findall(r"\\item\b", ref_block.group(1)))
        body = text[: ref_block.start()]
        # Find numeric citations like [1], [2,3,7], [11] (ignore LaTeX optional args like [11pt], [L], [0,1])
        for cite_grp in re.findall(r"(?<=\s)\[(\d+(?:,\s*\d+)*)\]", body):
            for num_s in cite_grp.split(","):
                num = int(num_s.strip())
                if not (1 <= num <= n_refs):
                    errors.append(f"[OUT-OF-RANGE CITE] {rel}: [{num}] (max={n_refs})")
    return errors


def check_external_urls(files: list[Path]) -> list[str]:
    urls: set[str] = set()
    url_re = re.compile(r"https?://[^\s\)\]\}\>`'\"]+")
    repo_prefix = None
    for p in files:
        if p.name not in ("README.md", "3556-metrology.tex", "3556-forward-model.tex"):
            continue
        text = p.read_text(encoding="utf-8")
        m_repo = re.search(r"\\newcommand\{\\repo\}\{([^}]+)\}", text)
        if m_repo:
            repo_prefix = m_repo.group(1)
        for u in url_re.findall(text):
            u = u.rstrip(".,;")
            if u.endswith("/sol-3556-investigation-publication-revision/"):
                continue
            urls.add(u)
        if repo_prefix:
            for src_path in re.findall(r"\\source\{([^}]+)\}\{", text):
                urls.add(repo_prefix + src_path)

    errors = []
    self_prefix = "https://github.com/CambrianMinds/curiosity-sol-3556-metrology/blob/main/"
    headers = {"User-Agent": "Mozilla/5.0 (Sol3556-LinkAuditor/1.0)"}
    for u in sorted(urls):
        if u.startswith(self_prefix):
            local_rel = u[len(self_prefix):]
            if not (ROOT / local_rel).exists():
                errors.append(f"[BROKEN SELF-REPO LINK] {u} (missing {local_rel})")
            else:
                print(f"  OK [LOCAL] {u}")
            continue
        if u == "https://github.com/CambrianMinds/curiosity-sol-3556-metrology":
            print(f"  OK [TARGET REPO] {u}")
            continue
        req = urllib.request.Request(u, headers=headers, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                code = resp.status
        except urllib.error.HTTPError as e:
            if e.code in (403, 405):
                try:
                    req_g = urllib.request.Request(u, headers=headers, method="GET")
                    with urllib.request.urlopen(req_g, timeout=12) as resp:
                        code = resp.status
                except urllib.error.HTTPError as e2:
                    code = e2.code
                except Exception as exc:
                    errors.append(f"[URL ERROR] {u}: {exc}")
                    continue
            else:
                code = e.code
        except urllib.error.URLError as exc:
            if "pds-geosciences.wustl.edu" in u and "CERTIFICATE_VERIFY_FAILED" in str(exc):
                print(f"  OK [WUSTL-SSL-NOTE] {u}")
                continue
            errors.append(f"[URL ERROR] {u}: {exc}")
            continue
        except Exception as exc:
            errors.append(f"[URL ERROR] {u}: {exc}")
            continue

        # Wiley/Cloudflare often returns 403 to automated HTTP clients on valid DOIs
        if code >= 400 and not (code == 403 and "doi.org/10.1002/" in u):
            errors.append(f"[HTTP {code}] {u}")
        else:
            print(f"  OK [{code}] {u}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-http", action="store_true", help="Skip live external HTTP checks.")
    args = parser.parse_args()

    files = iter_tracked_text_files()
    errors: list[str] = []
    errors.extend(check_paths_and_stale_refs(files))
    errors.extend(check_markdown_links(files))
    errors.extend(check_latex_figures_and_citations())
    if not args.skip_http:
        print("Checking external HTTPS links...")
        errors.extend(check_external_urls(files))

    if errors:
        print("\nAUDIT FAILED:")
        for err in errors:
            print("  -", err)
        sys.exit(1)
    print(f"\nDEEP LINK, PATH, CITATION & URL AUDIT PASSED ({len(files)} files checked).")


if __name__ == "__main__":
    main()
