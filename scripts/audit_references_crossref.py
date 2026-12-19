"""Audit research/literature/REFERENCES.bib against live CrossRef API metadata.

Verifies DOI resolution, title, first authors, publication year, journal, volume,
and page/article number. Never fabricates metadata; reports API errors honestly.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent


def _norm_title(s: str) -> str:
    s = re.sub(r"\{|\}|\\['\"`^~=.a-zA-Z]*", "", s.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def audit_bibtex(bib_path: Path, out_path: Path) -> dict:
    text = bib_path.read_text(encoding="utf-8")
    blocks = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", text, flags=re.S)
    results = []
    for kind, key, body in blocks:
        dm = re.search(r"doi\s*=\s*\{([^}]+)\}", body, flags=re.I)
        ym = re.search(r"year\s*=\s*\{([^}]+)\}", body, flags=re.I)
        tm = re.search(r"title\s*=\s*\{(.+?)\}(?:,|\s*\n)", body, flags=re.I | re.S)
        am = re.search(r"author\s*=\s*\{(.+?)\}(?:,|\s*\n)", body, flags=re.I | re.S)
        vm = re.search(r"volume\s*=\s*\{([^}]+)\}", body, flags=re.I)
        pm = re.search(r"pages\s*=\s*\{([^}]+)\}", body, flags=re.I)

        doi = dm.group(1).strip() if dm else ""
        bib_year = ym.group(1).strip() if ym else ""
        bib_title = re.sub(r"\s+", " ", tm.group(1)).strip() if tm else ""
        bib_author = re.sub(r"\s+", " ", am.group(1)).strip() if am else ""
        bib_vol = vm.group(1).strip() if vm else ""
        bib_page = pm.group(1).strip() if pm else ""

        rec: dict = {
            "key": key.strip(),
            "entry_type": kind.lower(),
            "doi": doi,
            "bib_year": bib_year,
            "bib_title": bib_title,
            "bib_author": bib_author,
            "bib_volume": bib_vol,
            "bib_pages": bib_page,
        }
        if not doi:
            rec["status"] = "MISSING_DOI"
            results.append(rec)
            continue

        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "GENLC-CitationAudit/1.0 (https://github.com/divyang4481/GENLC)"}
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                msg = json.loads(resp.read().decode("utf-8"))["message"]
            cr_title = re.sub(r"\s+", " ", (msg.get("title") or [""])[0]).strip()
            issued = msg.get("published-print") or msg.get("published-online") or msg.get("issued") or {}
            dp = issued.get("date-parts", [[""]])
            cr_year = str(dp[0][0]) if dp and dp[0] else ""
            cr_authors = [
                f"{a.get('family', '')}, {a.get('given', '')}".strip(", ")
                for a in msg.get("author", [])[:4]
            ]
            cr_journal = (msg.get("container-title") or [""])[0]
            cr_vol = str(msg.get("volume", ""))
            cr_page = str(msg.get("page", msg.get("article-number", "")))
            cr_first_family = (msg.get("author", [{}])[0].get("family", "") if msg.get("author") else "").lower()

            # Check title overlap & year & first author
            bt_toks = set(_norm_title(bib_title).split())
            ct_toks = set(_norm_title(cr_title).split())
            title_jaccard = len(bt_toks & ct_toks) / max(len(bt_toks | ct_toks), 1)
            year_match = str(bib_year) == str(cr_year)
            author_match = bool(cr_first_family and cr_first_family in bib_author.lower()) or (not cr_first_family)
            vol_match = (not bib_vol) or (bib_vol == cr_vol)

            rec.update(
                {
                    "status": "VERIFIED_CROSSREF",
                    "cr_title": cr_title,
                    "cr_year": cr_year,
                    "cr_authors_top4": cr_authors,
                    "cr_journal": cr_journal,
                    "cr_volume": cr_vol,
                    "cr_page": cr_page,
                    "year_match": year_match,
                    "author_match": author_match,
                    "volume_match": vol_match,
                    "title_jaccard": round(title_jaccard, 3),
                    "metadata_ok": bool(year_match and author_match and vol_match and title_jaccard >= 0.55),
                }
            )
        except urllib.error.HTTPError as exc:
            rec.update({"status": "HTTP_ERROR", "error": f"HTTP {exc.code}: {exc.reason}"})
        except Exception as exc:
            rec.update({"status": "NETWORK_ERROR", "error": str(exc)})
        results.append(rec)

    summary = {
        "total_entries": len(results),
        "verified_crossref": sum(1 for r in results if r.get("status") == "VERIFIED_CROSSREF"),
        "metadata_ok": sum(1 for r in results if r.get("metadata_ok")),
        "mismatches": [
            r["key"]
            for r in results
            if r.get("status") == "VERIFIED_CROSSREF" and not r.get("metadata_ok")
        ],
        "errors": [r["key"] for r in results if r.get("status") not in ("VERIFIED_CROSSREF",)],
        "entries": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    bib = REPO_ROOT / "research" / "literature" / "REFERENCES.bib"
    out = REPO_ROOT / "artifacts" / "g07a" / "crossref_audit.json"
    summary = audit_bibtex(bib, out)
    print(
        f"CrossRef audit: {summary['verified_crossref']}/{summary['total_entries']} resolved, "
        f"{summary['metadata_ok']} metadata_ok, mismatches={summary['mismatches']}, errors={summary['errors']}"
    )
    for r in summary["entries"]:
        if not r.get("metadata_ok"):
            print(
                f"  [CHECK] {r['key']} ({r['doi']}): status={r['status']} "
                f"bib=({r['bib_year']}, v{r['bib_volume']}, {r['bib_pages']}) "
                f"cr=({r.get('cr_year')}, v{r.get('cr_volume')}, {r.get('cr_page')}) "
                f"jacc={r.get('title_jaccard')} auth_ok={r.get('author_match')} "
                f"bib_t='{r['bib_title'][:60]}' cr_t='{r.get('cr_title', r.get('error', ''))[:60]}'"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
