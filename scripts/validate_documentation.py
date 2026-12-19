"""Validate GENLC Markdown links, SVG XML, Mermaid files, BibTeX DOIs, and report traceability."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parent.parent


def check_markdown_links(md_files: list[Path]) -> list[str]:
    errors: list[str] = []
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)#\s]+)(?:#[^)\s]*)?\)")
    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="ignore")
        # Strip fenced code blocks and math blocks to avoid false positives on example syntax or V_H[n](r)
        stripped = re.sub(r"```.*?```", "", text, flags=re.S)
        stripped = re.sub(r"\$\$.*?\$\$", "", stripped, flags=re.S)
        stripped = re.sub(r"\$[^$\n]+\$", "", stripped)
        for m in link_re.finditer(stripped):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"Broken link in {md.relative_to(REPO_ROOT)}: -> {target}")
    return errors


def check_svgs() -> tuple[int, list[str]]:
    errors: list[str] = []
    svgs = sorted((REPO_ROOT / "docs" / "assets").rglob("*.svg"))
    for svg in svgs:
        try:
            root = ET.parse(svg).getroot()
            if not root.tag.endswith("svg"):
                errors.append(f"Invalid SVG root in {svg.relative_to(REPO_ROOT)}: {root.tag}")
        except ET.ParseError as exc:
            errors.append(f"XML parse error in {svg.relative_to(REPO_ROOT)}: {exc}")
    return len(svgs), errors


def check_mermaid_files() -> tuple[int, list[str]]:
    errors: list[str] = []
    mmds = sorted((REPO_ROOT / "docs" / "assets" / "mermaid").glob("*.mmd"))
    valid_heads = ("flowchart", "graph", "sequenceDiagram", "stateDiagram", "classDiagram", "erDiagram", "xychart-beta")
    for mmd in mmds:
        first_line = next((ln.strip() for ln in mmd.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
        if not first_line.startswith(valid_heads):
            errors.append(f"Invalid Mermaid header in {mmd.relative_to(REPO_ROOT)}: '{first_line}'")
    return len(mmds), errors


def check_bibtex() -> tuple[int, list[str]]:
    bib_path = REPO_ROOT / "research" / "literature" / "REFERENCES.bib"
    if not bib_path.exists():
        return 0, ["Missing research/literature/REFERENCES.bib"]
    text = bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{([^,]+),", text)
    dois = re.findall(r"doi\s*=\s*\{([^}]+)\}", text, flags=re.I)
    errors = []
    if len(entries) != len(set(entries)):
        errors.append("Duplicate BibTeX keys detected in REFERENCES.bib")
    if len(dois) < len(entries):
        errors.append(f"Some BibTeX entries lack DOIs ({len(dois)} DOIs for {len(entries)} entries)")
    for d in dois:
        if not d.startswith("10."):
            errors.append(f"Malformed DOI in REFERENCES.bib: {d}")
    return len(entries), errors


def check_latex_delimiters(md_files: list[Path]) -> list[str]:
    errors: list[str] = []
    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="ignore")
        no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        # Count display $$ fences (must be even)
        dd_count = len(re.findall(r"\$\$", no_code))
        if dd_count % 2 != 0:
            errors.append(f"Unbalanced $$ display math delimiter in {md.relative_to(REPO_ROOT)} (count={dd_count})")
    return errors


def main() -> int:
    md_files = (
        [REPO_ROOT / "README.md"]
        + sorted((REPO_ROOT / "docs").rglob("*.md"))
        + sorted((REPO_ROOT / "research").rglob("*.md"))
    )
    md_files = [p for p in md_files if p.exists()]

    link_errs = check_markdown_links(md_files)
    n_svg, svg_errs = check_svgs()
    n_mmd, mmd_errs = check_mermaid_files()
    n_bib, bib_errs = check_bibtex()
    tex_errs = check_latex_delimiters(md_files)

    all_errs = link_errs + svg_errs + mmd_errs + bib_errs + tex_errs
    print(f"Checked {len(md_files)} Markdown files, {n_svg} SVGs, {n_mmd} Mermaid files, {n_bib} BibTeX entries.")
    if all_errs:
        for e in all_errs:
            print("ERROR:", e)
        return 1
    print("DOCUMENTATION VALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
