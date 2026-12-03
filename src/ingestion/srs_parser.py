"""Deterministic PyMuPDF parser for the Odoo ERP SRS PDF (Phase 3 Stage 2, no LLM)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Pages 1-based to skip (pages 3..8 are the Table of Contents; Rule R1)
TOC_PAGES_1BASED = frozenset(range(3, 9))

HEADER_LINE_1_RE = re.compile(r"^Odoo ERP System\s*[—–-]\s*Software Requirements Specification$")
HEADER_LINE_2_RE = re.compile(r"^Controlled baseline\s*•\s*Version 1\.0\s*•\s*11 October 2026$")
PAGE_NUM_RE = re.compile(r"^Page \d+$")

FR_HEADING_RE = re.compile(r"^(FR-([A-Z]+)-(\d{3}))\s*[—–-]\s*(.+)$")
CHAPTER_HEADING_RE = re.compile(r"^(\d+)\.\s+([A-Z].+)$")
SUBSECTION_HEADING_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z].+)$")
RANGE_RE = re.compile(r"([A-Z]+-(?:[A-Z]+-)?\d+)\s+to\s+([A-Z]+-(?:[A-Z]+-)?\d+)")

FR_FIELD_LABELS: tuple[tuple[str, str], ...] = (
    ("Requirement:", "requirement"),
    ("Rationale:", "rationale"),
    ("Preconditions:", "preconditions"),
    ("Main flow:", "main_flow"),
    ("Exception handling:", "exception_handling"),
    ("Acceptance evidence:", "acceptance_evidence"),
)
FR_REQUIRED_FIELDS = tuple(field for _, field in FR_FIELD_LABELS)

EXPECTED_COUNTS = {
    "fr": 115,
    "nfr": 20,
    "br": 20,
    "ac": 18,
    "appendix_a": 15,
}

# Approved sole known source-PDF discrepancy: Page 60 Appendix B omits Chapter 20 Quality Management.
ALLOWED_APPENDIX_B_OMISSIONS: frozenset[str] = frozenset(f"FR-QLT-{i:03d}" for i in range(1, 7))


@dataclass(slots=True)
class SrsParserSettings:
    srs_path: Path
    processed_dir: Path
    srs_data_version: str

    @classmethod
    def from_env(cls) -> "SrsParserSettings":
        load_dotenv(PROJECT_ROOT / ".env")
        raw_srs = os.getenv("SRS_PATH", "").strip().strip('"').strip("'")
        if not raw_srs:
            raise ValueError("SRS_PATH is missing in .env")
        srs_p = Path(raw_srs)
        srs_path = srs_p.resolve() if srs_p.is_absolute() else (PROJECT_ROOT / srs_p).resolve()
        if not srs_path.exists():
            raise FileNotFoundError(f"SRS PDF not found: {srs_path}")

        proc_raw = Path(os.getenv("PROCESSED_DIR", "./processed"))
        processed_dir = proc_raw.resolve() if proc_raw.is_absolute() else (PROJECT_ROOT / proc_raw).resolve()
        version = os.getenv("SRS_DATA_VERSION", "v1").strip() or "v1"
        return cls(srs_path=srs_path, processed_dir=processed_dir, srs_data_version=version)


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _join_lines(lines: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def strip_page_headers_footers(raw_text: str) -> list[str]:
    """Strip repeating SRS page header/footer lines and return remaining non-empty lines."""
    cleaned: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if HEADER_LINE_1_RE.match(stripped) or HEADER_LINE_2_RE.match(stripped) or PAGE_NUM_RE.match(stripped):
            continue
        cleaned.append(stripped)
    return cleaned


def _expand_id_range(range_expr: str) -> list[str]:
    """Expand Appendix B range expression(s) like 'FR-HR-001 to FR-HR-003; FR-PAY-001 to FR-PAY-003'."""
    expanded: list[str] = []
    for part in range_expr.split(";"):
        part_clean = part.strip()
        if not part_clean:
            continue
        m = RANGE_RE.fullmatch(part_clean)
        if not m:
            raise ValueError(f"Unrecognized Appendix B range expression: {part_clean!r}")
        start_id, end_id = m.group(1), m.group(2)
        s_prefix, s_num = start_id.rsplit("-", 1)
        e_prefix, e_num = end_id.rsplit("-", 1)
        if s_prefix != e_prefix:
            raise ValueError(f"Mismatched prefixes in range {part_clean!r}")
        width = len(s_num)
        for num in range(int(s_num), int(e_num) + 1):
            expanded.append(f"{s_prefix}-{num:0{width}d}")
    return expanded


def _parse_section3_and_chapters_and_frs(
    tagged_lines: list[tuple[int, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse Section 3 processes, Chapters 5..21 metadata, and all FR blocks cleanly across page breaks."""
    processes: list[dict[str, Any]] = []
    chapters: list[dict[str, Any]] = []
    frs: list[dict[str, Any]] = []

    in_section_3 = False
    cur_proc: dict[str, Any] | None = None
    cur_chapter: dict[str, Any] | None = None
    chapter_mode: str | None = None  # "purpose" | "records" | None
    cur_fr: dict[str, Any] | None = None
    cur_fr_field: str | None = None
    current_chapter_num: int | None = None
    current_chapter_title: str = ""

    def _flush_proc() -> None:
        nonlocal cur_proc
        if cur_proc is not None:
            processes.append(
                {
                    "block_type": "section_3_process",
                    "id": cur_proc["id"],
                    "name": cur_proc["name"],
                    "text": _join_lines(cur_proc["lines"]),
                    "page_numbers": sorted(cur_proc["pages"]),
                }
            )
            cur_proc = None

    def _flush_chapter() -> None:
        nonlocal cur_chapter, chapter_mode
        if cur_chapter is not None:
            records_raw = _join_lines(cur_chapter["records_lines"])
            records_list = [
                item.strip().rstrip(".")
                for item in records_raw.rstrip(".").split(",")
                if item.strip().rstrip(".")
            ]
            chapters.append(
                {
                    "block_type": "chapter",
                    "id": f"CH-{cur_chapter['chapter_number']:02d}",
                    "chapter_number": cur_chapter["chapter_number"],
                    "chapter_title": cur_chapter["chapter_title"],
                    "purpose_and_scope": _join_lines(cur_chapter["purpose_lines"]),
                    "principal_business_records": records_raw,
                    "principal_business_records_items": records_list,
                    "page_numbers": sorted(cur_chapter["pages"]),
                }
            )
            cur_chapter = None
        chapter_mode = None

    def _flush_fr() -> None:
        nonlocal cur_fr, cur_fr_field
        if cur_fr is not None:
            item: dict[str, Any] = {
                "block_type": "fr",
                "id": cur_fr["id"],
                "family": cur_fr["family"],
                "number": cur_fr["number"],
                "title": cur_fr["title"],
                "chapter_number": cur_fr["chapter_number"],
                "chapter_title": cur_fr["chapter_title"],
                "page_numbers": sorted(cur_fr["pages"]),
            }
            for field in FR_REQUIRED_FIELDS:
                item[field] = _join_lines(cur_fr["fields"][field])
            frs.append(item)
            cur_fr = None
        cur_fr_field = None

    for page_num, line in tagged_lines:
        # Top-level section headings
        ch_match = CHAPTER_HEADING_RE.match(line)
        if ch_match and not FR_HEADING_RE.match(line):
            sec_num = int(ch_match.group(1))
            sec_title = ch_match.group(2).strip()
            _flush_fr()
            _flush_chapter()
            _flush_proc()
            in_section_3 = sec_num == 3
            current_chapter_num = sec_num
            current_chapter_title = sec_title
            if 5 <= sec_num <= 21:
                cur_chapter = {
                    "chapter_number": sec_num,
                    "chapter_title": sec_title,
                    "purpose_lines": [],
                    "records_lines": [],
                    "pages": {page_num},
                }
            # Once section 22 starts, stop scanning FRs/Section 3/Chapters 5..21
            if sec_num >= 22:
                break
            continue

        # Section 3 subsections
        if in_section_3:
            sub_m = SUBSECTION_HEADING_RE.match(line)
            if sub_m and sub_m.group(1).startswith("3."):
                _flush_proc()
                cur_proc = {
                    "id": sub_m.group(1),
                    "name": sub_m.group(2).strip(),
                    "lines": [],
                    "pages": {page_num},
                }
                continue
            if cur_proc is not None:
                cur_proc["lines"].append(line)
                cur_proc["pages"].add(page_num)
            continue

        # Chapter 5..21 sub-headers
        if cur_chapter is not None:
            if line == "Purpose and scope":
                chapter_mode = "purpose"
                cur_chapter["pages"].add(page_num)
                continue
            if line == "Principal business records":
                chapter_mode = "records"
                cur_chapter["pages"].add(page_num)
                continue
            if line == "Functional requirements":
                _flush_chapter()
                continue
            if chapter_mode == "purpose":
                cur_chapter["purpose_lines"].append(line)
                cur_chapter["pages"].add(page_num)
                continue
            if chapter_mode == "records":
                cur_chapter["records_lines"].append(line)
                cur_chapter["pages"].add(page_num)
                continue

        # FR heading
        fr_m = FR_HEADING_RE.match(line)
        if fr_m:
            _flush_fr()
            _flush_chapter()
            cur_fr = {
                "id": fr_m.group(1),
                "family": fr_m.group(2),
                "number": int(fr_m.group(3)),
                "title": fr_m.group(4).strip(),
                "chapter_number": current_chapter_num,
                "chapter_title": current_chapter_title,
                "pages": {page_num},
                "fields": {field: [] for field in FR_REQUIRED_FIELDS},
            }
            cur_fr_field = None
            continue

        # Fields inside active FR block
        if cur_fr is not None:
            matched_label = False
            for label, field_key in FR_FIELD_LABELS:
                if line.startswith(label):
                    cur_fr_field = field_key
                    rest = line[len(label) :].strip()
                    if rest:
                        cur_fr["fields"][field_key].append(rest)
                    cur_fr["pages"].add(page_num)
                    matched_label = True
                    break
            if not matched_label and cur_fr_field is not None:
                cur_fr["fields"][cur_fr_field].append(line)
                cur_fr["pages"].add(page_num)

    _flush_proc()
    _flush_chapter()
    _flush_fr()
    return processes, chapters, frs


def _parse_tables_from_pages(doc: pymupdf.Document) -> dict[str, list[dict[str, Any]]]:
    """Extract all structured SRS tables (2.3, BR, NFR, AC, 30.1, Glossary, Appendix A, Appendix B)."""
    out: dict[str, list[dict[str, Any]]] = {
        "section_2_3": [],
        "br": [],
        "nfr": [],
        "ac": [],
        "traceability_30_1": [],
        "glossary": [],
        "appendix_a": [],
        "appendix_b": [],
    }

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        if page_num <= 2 or page_num in TOC_PAGES_1BASED:
            continue

        finder = doc[page_idx].find_tables()
        for table in finder.tables:
            rows = table.extract()
            if not rows or len(rows) < 2:
                continue
            header = [_clean_cell(c) for c in rows[0]]
            body = [[_clean_cell(c) for c in r] for r in rows[1:]]

            if header == ["User class", "Responsibilities", "Access principle"]:
                out["section_2_3"].append(
                    {
                        "block_type": "section_2_3",
                        "id": "2.3",
                        "title": "User classes",
                        "page_numbers": [page_num],
                        "rows": [
                            {
                                "user_class": r[0],
                                "responsibilities": r[1],
                                "access_principle": r[2],
                            }
                            for r in body
                            if any(r)
                        ],
                    }
                )
            elif header == ["ID", "Rule", "Mandatory behavior"]:
                for r in body:
                    if not r[0].startswith("BR-"):
                        continue
                    out["br"].append(
                        {
                            "block_type": "br",
                            "id": r[0],
                            "name": r[1],
                            "mandatory_behavior": r[2],
                            "page_numbers": [page_num],
                        }
                    )
            elif header == ["ID", "Quality attribute", "Requirement"]:
                for r in body:
                    if not r[0].startswith("NFR-"):
                        continue
                    out["nfr"].append(
                        {
                            "block_type": "nfr",
                            "id": r[0],
                            "quality_attribute": r[1],
                            "requirement": r[2],
                            "page_numbers": [page_num],
                        }
                    )
            elif header == ["ID", "Acceptance area", "Pass condition"]:
                for r in body:
                    if not r[0].startswith("AC-"):
                        continue
                    out["ac"].append(
                        {
                            "block_type": "ac",
                            "id": r[0],
                            "acceptance_area": r[1],
                            "pass_condition": r[2],
                            "page_numbers": [page_num],
                        }
                    )
            elif header == ["Requirement family", "Primary process", "Verification evidence"]:
                out["traceability_30_1"].append(
                    {
                        "block_type": "traceability_30_1",
                        "id": "30.1",
                        "title": "Traceability",
                        "page_numbers": [page_num],
                        "rows": [
                            {
                                "requirement_family": r[0],
                                "primary_process": r[1],
                                "verification_evidence": r[2],
                            }
                            for r in body
                            if any(r)
                        ],
                    }
                )
            elif header == ["Term", "Definition"]:
                for r in body:
                    if not r[0]:
                        continue
                    out["glossary"].append(
                        {
                            "block_type": "glossary",
                            "id": r[0],
                            "term": r[0],
                            "definition": r[1],
                            "page_numbers": [page_num],
                        }
                    )
            elif header == ["ID", "Scenario", "Steps / expected outcome"]:
                for r in body:
                    if not r[0].startswith("A-"):
                        continue
                    out["appendix_a"].append(
                        {
                            "block_type": "appendix_a",
                            "id": r[0],
                            "scenario": r[1],
                            "steps_expected_outcome": r[2],
                            "page_numbers": [page_num],
                        }
                    )
            elif header == ["Area", "Requirement identifiers"]:
                for r in body:
                    if not r[0]:
                        continue
                    expected_ids = _expand_id_range(r[1])
                    out["appendix_b"].append(
                        {
                            "block_type": "appendix_b",
                            "id": r[0],
                            "area": r[0],
                            "requirement_identifiers": r[1],
                            "expected_ids": expected_ids,
                            "expected_count": len(expected_ids),
                            "page_numbers": [page_num],
                        }
                    )

    return out


def validate_parsed_srs(blocks: dict[str, list[dict[str, Any]]], *, strict: bool = True) -> dict[str, Any]:
    """Validate counts, unique IDs, required FR fields, and Appendix B coverage."""
    errors: list[str] = []

    counts = {k: len(blocks[k]) for k in EXPECTED_COUNTS}
    for key, expected in EXPECTED_COUNTS.items():
        if counts[key] != expected:
            errors.append(f"Count mismatch for {key}: got {counts[key]}, expected {expected}")

    # Unique IDs
    duplicate_ids: dict[str, list[str]] = {}
    for key in ("fr", "nfr", "br", "ac", "appendix_a"):
        seen = Counter(item["id"] for item in blocks[key])
        dups = sorted(k for k, v in seen.items() if v > 1)
        if dups:
            duplicate_ids[key] = dups
            errors.append(f"Duplicate IDs in {key}: {dups}")

    # Every FR must have all 6 non-empty fields
    fr_field_exceptions: list[dict[str, Any]] = []
    for item in blocks["fr"]:
        missing = [f for f in FR_REQUIRED_FIELDS if not item.get(f, "").strip()]
        if missing:
            fr_field_exceptions.append({"id": item["id"], "missing_fields": missing})
    if fr_field_exceptions:
        errors.append(f"FR blocks missing required fields: {fr_field_exceptions}")

    # Compare parsed IDs against Appendix B ranges
    app_b_rows = blocks["appendix_b"]
    extra_in_parsed: list[str] = []
    missing_from_parsed: list[str] = []
    approved_omissions: list[str] = []
    unapproved_extra: list[str] = []
    if not app_b_rows:
        errors.append("Appendix B coverage table was not parsed.")
    else:
        parsed_req_ids = {item["id"] for k in ("fr", "nfr", "br", "ac") for item in blocks[k]}
        app_b_expected_all: list[str] = []
        for row in app_b_rows:
            exp_ids = row["expected_ids"]
            app_b_expected_all.extend(exp_ids)
            missing_in_area = sorted(set(exp_ids) - parsed_req_ids)
            if missing_in_area:
                errors.append(f"Appendix B area '{row['area']}' missing IDs: {missing_in_area}")

        missing_from_parsed = sorted(set(app_b_expected_all) - parsed_req_ids)
        extra_in_parsed = sorted(parsed_req_ids - set(app_b_expected_all))
        approved_omissions = sorted(set(extra_in_parsed) & ALLOWED_APPENDIX_B_OMISSIONS)
        unapproved_extra = sorted(set(extra_in_parsed) - ALLOWED_APPENDIX_B_OMISSIONS)
        if unapproved_extra:
            errors.append(f"Parsed IDs not listed in Appendix B (outside approved QLT exception): {unapproved_extra}")
        if len(app_b_expected_all) != len(set(app_b_expected_all)):
            errors.append("Duplicate IDs expanded inside Appendix B.")

    fr_by_family = dict(sorted(Counter(item["family"] for item in blocks["fr"]).items()))

    summary = {
        "counts": counts,
        "expected_counts": dict(EXPECTED_COUNTS),
        "extra_counts": {
            "section_2_3": len(blocks["section_2_3"]),
            "section_3_process": len(blocks["section_3_process"]),
            "chapters_5_to_21": len(blocks["chapter"]),
            "traceability_30_1": len(blocks["traceability_30_1"]),
            "traceability_30_1_rows": sum(len(x["rows"]) for x in blocks["traceability_30_1"]),
            "glossary": len(blocks["glossary"]),
            "appendix_b": len(blocks["appendix_b"]),
        },
        "fr_by_family": fr_by_family,
        "duplicate_ids": duplicate_ids,
        "fr_field_exceptions": fr_field_exceptions,
        "appendix_b_total_listed_ids": sum(len(r["expected_ids"]) for r in app_b_rows),
        "appendix_b_missing_from_parsed": missing_from_parsed,
        "parsed_ids_not_in_appendix_b": extra_in_parsed,
        "known_appendix_b_omissions": approved_omissions,
        "unapproved_appendix_b_extra_ids": unapproved_extra,
        "appendix_b_exact_match": bool(app_b_rows) and not extra_in_parsed and not missing_from_parsed,
        "appendix_b_discrepancy": (
            f"Source PDF Page 60 Appendix B omits {len(approved_omissions)} Quality Management IDs "
            f"({approved_omissions[0]}..{approved_omissions[-1]}) defined in Chapter 20; accepted per explicit user approval."
            if approved_omissions
            else None
        ),
        "validation_passed": len(errors) == 0,
        "errors": errors,
    }
    if strict and errors:
        raise ValueError("SRS validation failed:\n  - " + "\n  - ".join(errors))
    return summary


def parse_srs_pdf(
    srs_path: Path,
    output_path: Path | None = None,
    *,
    strict: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Parse the SRS deterministically and write JSONL only after successful validation."""
    doc = pymupdf.open(srs_path)
    try:
        tagged_lines: list[tuple[int, str]] = []
        for idx in range(len(doc)):
            page_num = idx + 1
            if page_num <= 2 or page_num in TOC_PAGES_1BASED:
                continue
            for line in strip_page_headers_footers(doc[idx].get_text("text")):
                tagged_lines.append((page_num, line))

        processes, chapters, frs = _parse_section3_and_chapters_and_frs(tagged_lines)
        tables = _parse_tables_from_pages(doc)
    finally:
        doc.close()

    blocks: dict[str, list[dict[str, Any]]] = {
        "section_2_3": tables["section_2_3"],
        "section_3_process": processes,
        "chapter": chapters,
        "fr": frs,
        "br": tables["br"],
        "nfr": tables["nfr"],
        "ac": tables["ac"],
        "traceability_30_1": tables["traceability_30_1"],
        "glossary": tables["glossary"],
        "appendix_a": tables["appendix_a"],
        "appendix_b": tables["appendix_b"],
    }
    summary = validate_parsed_srs(blocks, strict=strict)

    if output_path is not None and summary["validation_passed"]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_suffix(".jsonl.tmp")
        ordered_types = (
            "section_2_3",
            "section_3_process",
            "chapter",
            "fr",
            "br",
            "nfr",
            "ac",
            "traceability_30_1",
            "glossary",
            "appendix_a",
            "appendix_b",
        )
        written = 0
        with tmp.open("w", encoding="utf-8") as f:
            for btype in ordered_types:
                for rec in blocks[btype]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
        tmp.replace(output_path)
        summary["output_path"] = str(output_path)
        summary["total_blocks_written"] = written

    return blocks, summary


def load_srs_blocks(jsonl_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load processed/srs_blocks.jsonl grouped by block_type."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            grouped.setdefault(rec["block_type"], []).append(rec)
    return grouped


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _print_samples_and_traceability(
    srs_path: Path,
    blocks: dict[str, list[dict[str, Any]]],
    *,
    sample_count: int = 3,
    seed: int = 42,
) -> None:
    quality_req = next(rec for rec in blocks["fr"] if rec["id"] == "FR-QLT-001")
    other_reqs = [rec for rec in (*blocks["fr"], *blocks["nfr"], *blocks["br"]) if rec is not quality_req]
    rng = random.Random(seed)
    chosen = [quality_req, *rng.sample(other_reqs, k=min(sample_count - 1, len(other_reqs)))]

    doc = pymupdf.open(srs_path)
    try:
        print(f"\n=== {len(chosen)} Parsed Requirements vs Raw Page Text (seed={seed}) ===")
        for idx, rec in enumerate(chosen, start=1):
            pages = rec["page_numbers"]
            raw_pages_text = "\n".join(
                f"[Raw Page {p}]\n{doc[p - 1].get_text('text').strip()}" for p in pages
            )
            print(f"\n--- Sample {idx}/{len(chosen)}: {rec['id']} (block_type={rec['block_type']}, pages={pages}) ---")
            print("[Parsed JSON]")
            print(json.dumps(rec, ensure_ascii=False, indent=2))
            print("[Raw PDF Page Text (excerpt around ID)]")
            pos = raw_pages_text.find(rec["id"])
            if pos >= 0:
                start = max(0, pos - 120)
                end = min(len(raw_pages_text), pos + 900)
                print(raw_pages_text[start:end])
            else:
                print(raw_pages_text[:900])
    finally:
        doc.close()

    print("\n=== Parsed Section 30.1 Traceability Table ===")
    for tblock in blocks["traceability_30_1"]:
        for i, row in enumerate(tblock["rows"], start=1):
            print(
                f"{i:2d}. {row['requirement_family']}  |  {row['primary_process']}  |  {row['verification_evidence']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse Odoo ERP SRS PDF into processed/srs_blocks.jsonl.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampled requirements.")
    parser.add_argument("--samples", type=int, default=3, help="Number of sampled requirements to print.")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")

    settings = SrsParserSettings.from_env()
    out_path = settings.processed_dir / "srs_blocks.jsonl"
    # Return validation errors for reporting. The parser writes blocks only on success.
    blocks, summary = parse_srs_pdf(settings.srs_path, output_path=out_path, strict=False)
    summary["source_pdf_sha256"] = _file_sha256(settings.srs_path)
    report_path = settings.processed_dir / "srs_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_suffix(".json.tmp")
    report_tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_tmp.replace(report_path)

    print("=== PRISM Stage 2 SRS Parser Summary ===")
    print(f"SRS PDF: {settings.srs_path} (sha256={summary['source_pdf_sha256']})")
    print(f"Validation report: {report_path}")
    print("Validation summary:", json.dumps(summary, indent=2))

    if not summary["validation_passed"]:
        print(f"[STOPPED] SRS validation failed. Output JSONL was not written: {out_path}")
        return 1
    print(f"Output JSONL: {out_path} ({summary['total_blocks_written']} blocks)")
    _print_samples_and_traceability(settings.srs_path, blocks, sample_count=args.samples, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
