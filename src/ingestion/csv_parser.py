"""Load PRISM structured CSV sources and apply config/column_map.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_COLUMN_MAP_PATH = PROJECT_ROOT / "config" / "column_map.yaml"

_NA_SENTINELS = frozenset({"", "none", "null", "nan", "n/a", "na"})

CSV_FILENAMES: dict[str, str] = {
    "testcases": "testcases.csv",
    "test_execution": "test_execution.csv",
    "defects": "defects.csv",
}


@dataclass(slots=True)
class ParsedCSVRecord:
    """Single parsed row from a structured CSV source."""

    source_file: str
    row_index: int
    record_id: str
    fields: dict[str, str | None]
    raw: dict[str, str]


@dataclass(slots=True)
class ParsedCSVDataset:
    """Container for all three parsed PRISM structured CSV sources."""

    testcases: list[ParsedCSVRecord]
    test_executions: list[ParsedCSVRecord]
    defects: list[ParsedCSVRecord]
    column_map: dict[str, dict[str, str | None]]

    def counts(self) -> dict[str, int]:
        return {
            "testcases": len(self.testcases),
            "test_execution": len(self.test_executions),
            "defects": len(self.defects),
        }


def _resolve_dataset_dir(dataset_dir: Path | None = None) -> Path:
    if dataset_dir is not None:
        return dataset_dir.resolve()
    load_dotenv(PROJECT_ROOT / ".env")
    raw = Path(os.getenv("DATASET_DIR", "./dataset"))
    return raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


def load_column_map(path: Path | None = None) -> dict[str, dict[str, str | None]]:
    """Load and validate the logical-to-physical CSV column mapping."""
    map_path = (path or DEFAULT_COLUMN_MAP_PATH).resolve()
    if not map_path.exists():
        raise FileNotFoundError(f"Column map not found: {map_path}")
    data = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {map_path}, got {type(data).__name__}")
    for section in CSV_FILENAMES:
        if section not in data or not isinstance(data[section], dict):
            raise ValueError(f"Missing or invalid section '{section}' in {map_path}")
        if not data[section].get("id"):
            raise ValueError(f"Section '{section}' in {map_path} must map 'id'")
    return data


def _normalize_logical_value(value: str) -> str | None:
    cleaned = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if cleaned.casefold() in _NA_SENTINELS:
        return None
    return cleaned


def _normalize_raw_value(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def _parse_single_csv(
    csv_path: Path,
    section_name: str,
    mapping: dict[str, str | None],
) -> list[ParsedCSVRecord]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV source for '{section_name}': {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    headers = list(df.columns)
    header_set = set(headers)

    missing_cols = [
        f"{logical}->{actual}"
        for logical, actual in mapping.items()
        if actual is not None and actual not in header_set
    ]
    if missing_cols:
        raise ValueError(f"Columns in column_map missing from {csv_path.name}: {missing_cols}")

    id_col = mapping["id"]
    assert id_col is not None

    active_items = [(logical, actual) for logical, actual in mapping.items()]
    records: list[ParsedCSVRecord] = []

    # Iterate over raw tuple rows for speed and low memory overhead.
    col_index = {col: idx for idx, col in enumerate(headers)}
    id_idx = col_index[id_col]

    for row_idx, row in enumerate(df.itertuples(index=False, name=None), start=1):
        record_id = row[id_idx].strip()
        if not record_id:
            raise ValueError(f"Empty ID in {csv_path.name} row {row_idx} (column '{id_col}')")

        fields: dict[str, str | None] = {}
        for logical, actual in active_items:
            if actual is None:
                fields[logical] = None
            else:
                fields[logical] = _normalize_logical_value(row[col_index[actual]])

        raw = {col: _normalize_raw_value(row[i]) for i, col in enumerate(headers)}
        records.append(
            ParsedCSVRecord(
                source_file=csv_path.name,
                row_index=row_idx,
                record_id=record_id,
                fields=fields,
                raw=raw,
            )
        )

    del df
    return records


def parse_csv_sources(
    dataset_dir: Path | None = None,
    column_map_path: Path | None = None,
) -> ParsedCSVDataset:
    """Parse testcases.csv, test_execution.csv, and defects.csv using column_map.yaml."""
    resolved_dataset_dir = _resolve_dataset_dir(dataset_dir)
    structured_dir = resolved_dataset_dir / "structured"
    column_map = load_column_map(column_map_path)

    testcases = _parse_single_csv(
        structured_dir / CSV_FILENAMES["testcases"],
        "testcases",
        column_map["testcases"],
    )
    test_executions = _parse_single_csv(
        structured_dir / CSV_FILENAMES["test_execution"],
        "test_execution",
        column_map["test_execution"],
    )
    defects = _parse_single_csv(
        structured_dir / CSV_FILENAMES["defects"],
        "defects",
        column_map["defects"],
    )
    return ParsedCSVDataset(
        testcases=testcases,
        test_executions=test_executions,
        defects=defects,
        column_map=column_map,
    )


def _summarize_nullable(records: list[ParsedCSVRecord], field: str) -> tuple[int, int]:
    present = sum(1 for r in records if r.fields.get(field) is not None)
    return present, len(records) - present


def main() -> int:
    import psutil

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    dataset = parse_csv_sources()
    rss_after = proc.memory_info().rss / (1024 * 1024)

    print("=== CSV Parser Test Run ===")
    print("Record counts:", dataset.counts())
    for field in ("automation_framework", "submodule", "component"):
        present, missing = _summarize_nullable(dataset.testcases, field)
        print(f"  testcases.{field}: present={present}, none_or_missing={missing}")
    print(f"Process RSS: before={rss_before:.1f} MB, after={rss_after:.1f} MB")

    for label, sample in (
        ("testcase", dataset.testcases[0]),
        ("test_execution", dataset.test_executions[0]),
        ("defect", dataset.defects[0]),
    ):
        preview: dict[str, Any] = {
            "source_file": sample.source_file,
            "row_index": sample.row_index,
            "record_id": sample.record_id,
            "sample_fields": {k: sample.fields[k] for k in list(sample.fields)[:6]},
        }
        print(f"Sample {label}: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
