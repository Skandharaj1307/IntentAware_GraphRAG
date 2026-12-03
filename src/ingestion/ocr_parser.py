"""Parse screenshot OCR batch JSON files and assign versioned source IDs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(slots=True)
class ParsedOcrRecord:
    """Single parsed screenshot OCR record."""

    source_file: str
    file_path: str
    record_index_in_file: int
    source_id: str
    data_version: str
    bug_id: str
    execution_id: str
    test_case_id: str
    screen_name: str
    module: str
    buttons: list[str]
    labels: list[str]
    menus: list[str]
    dialog_boxes: list[str]
    tables: list[str]
    warning_messages: list[str]
    error_messages: list[str]
    field_values: dict[str, str]
    captured_time: str | None
    user_action: str
    raw_record: str


@dataclass(slots=True)
class ParsedOcrDataset:
    """All parsed screenshot OCR records across OCR_DIR/ocr_batch_*.json."""

    records: list[ParsedOcrRecord]
    files_processed: list[str]
    data_version: str


def resolve_ocr_settings(
    ocr_dir: Path | None = None,
    ocr_data_version: str | None = None,
) -> tuple[Path, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    if ocr_dir is None:
        raw_dir = os.getenv("OCR_DIR", "").strip()
        if not raw_dir:
            raise ValueError("OCR_DIR must be set in .env")
        raw_path = Path(raw_dir)
        resolved_dir = raw_path.resolve() if raw_path.is_absolute() else (PROJECT_ROOT / raw_path).resolve()
    else:
        resolved_dir = ocr_dir.resolve()

    version = (ocr_data_version or os.getenv("OCR_DATA_VERSION", "v1")).strip()
    if not version:
        raise ValueError("OCR_DATA_VERSION cannot be empty")
    return resolved_dir, version


def _clean_str_list(values: Any) -> list[str]:
    if not values:
        return []
    return [str(v).strip() for v in values if str(v).strip()]


def _clean_str_dict(values: Any) -> dict[str, str]:
    if not isinstance(values, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in values.items() if str(k).strip()}


def _require_str(item: dict[str, Any], key: str, source_id: str) -> str:
    val = str(item.get(key, "")).strip()
    if not val:
        raise ValueError(f"Missing required field '{key}' in {source_id}")
    return val


def parse_ocr_records(
    ocr_dir: Path | None = None,
    ocr_data_version: str | None = None,
) -> ParsedOcrDataset:
    """Parse all ocr_batch_*.json files under OCR_DIR into ParsedOcrRecord objects."""
    resolved_dir, version = resolve_ocr_settings(ocr_dir, ocr_data_version)
    if not resolved_dir.exists():
        raise FileNotFoundError(f"OCR directory not found: {resolved_dir}")

    batch_files = sorted(resolved_dir.glob("ocr_batch_*.json"))
    if not batch_files:
        raise FileNotFoundError(f"No ocr_batch_*.json files found in {resolved_dir}")

    records: list[ParsedOcrRecord] = []
    files_processed: list[str] = []

    for path in batch_files:
        files_processed.append(path.name)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON array in {path.name}, got {type(payload).__name__}")

        for idx, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object in {path.name}[{idx - 1}]")
            source_id = f"ocr_{version}:{path.stem}:record_{idx:06d}"

            bug_id = _require_str(item, "bug_id", source_id)
            execution_id = _require_str(item, "execution_id", source_id)
            test_case_id = _require_str(item, "test_case_id", source_id)
            screen_name = _require_str(item, "screen_name", source_id)
            module = _require_str(item, "module", source_id)
            user_action = _require_str(item, "user_action", source_id)
            captured_raw = str(item.get("captured_time", "")).strip()

            records.append(
                ParsedOcrRecord(
                    source_file=path.name,
                    file_path=path.name,
                    record_index_in_file=idx,
                    source_id=source_id,
                    data_version=version,
                    bug_id=bug_id,
                    execution_id=execution_id,
                    test_case_id=test_case_id,
                    screen_name=screen_name,
                    module=module,
                    buttons=_clean_str_list(item.get("buttons")),
                    labels=_clean_str_list(item.get("labels")),
                    menus=_clean_str_list(item.get("menus")),
                    dialog_boxes=_clean_str_list(item.get("dialog_boxes")),
                    tables=_clean_str_list(item.get("tables")),
                    warning_messages=_clean_str_list(item.get("warning_messages")),
                    error_messages=_clean_str_list(item.get("error_messages")),
                    field_values=_clean_str_dict(item.get("field_values")),
                    captured_time=captured_raw or None,
                    user_action=user_action,
                    raw_record=json.dumps(item, ensure_ascii=False),
                )
            )

    return ParsedOcrDataset(
        records=records,
        files_processed=files_processed,
        data_version=version,
    )


def main() -> int:
    import psutil

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    dataset = parse_ocr_records()
    rss_after = proc.memory_info().rss / (1024 * 1024)

    distinct_bugs = len({r.bug_id for r in dataset.records})
    distinct_triples = len({(r.bug_id, r.execution_id, r.test_case_id) for r in dataset.records})
    non_empty_warn = sum(1 for r in dataset.records if r.warning_messages)
    non_empty_err = sum(1 for r in dataset.records if r.error_messages)
    screen_matches_mod = sum(
        1 for r in dataset.records if r.screen_name.lower().startswith(r.module.lower())
    )

    print("=== OCR Parser Test Run ===")
    print(f"Data version: {dataset.data_version}")
    print(f"Files processed ({len(dataset.files_processed)}): {dataset.files_processed}")
    print(f"Parsed records: {len(dataset.records)}")
    print(f"Distinct Bug IDs: {distinct_bugs}")
    print(f"Distinct (bug, execution, testcase) triples: {distinct_triples}")
    print(f"Non-empty warning_messages: {non_empty_warn} | Non-empty error_messages: {non_empty_err}")
    print(f"screen_name starts with module: {screen_matches_mod} / {len(dataset.records)}")
    print(f"Process RSS: before={rss_before:.1f} MB, after={rss_after:.1f} MB")

    sample = dataset.records[0]
    print(
        "Sample record:",
        {
            "source_id": sample.source_id,
            "file_path": sample.file_path,
            "bug_id": sample.bug_id,
            "execution_id": sample.execution_id,
            "test_case_id": sample.test_case_id,
            "module": sample.module,
            "screen_name": sample.screen_name,
            "warning_messages": sample.warning_messages,
            "error_messages": sample.error_messages,
            "raw_record_chars": len(sample.raw_record),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
