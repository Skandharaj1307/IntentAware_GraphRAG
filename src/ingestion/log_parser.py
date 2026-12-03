"""Parse Odoo failure logs and normalize error messages deterministically."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BLOCK_SEPARATOR = "=" * 70

_HEADER_RE = re.compile(
    r"^Bug ID:\s*(\S+)\s*\|\s*Execution ID:\s*(\S+)\s*\|\s*Test Case ID:\s*(\S+)\s*$",
    re.MULTILINE,
)
_TIMESTAMP_RE = re.compile(r"^Timestamp:\s*(.+)$", re.MULTILINE)
_MODULE_RE = re.compile(r"^Module:\s*(.+)$", re.MULTILINE)
_USER_ACTION_RE = re.compile(r"^User Action:\s*(.+)$", re.MULTILINE)
_HTTP_STATUS_RE = re.compile(r"^HTTP Status:\s*(\d+)\s*$", re.MULTILINE)
_EXCEPTION_RE = re.compile(r"^Exception:\s*(\S+)\s*$", re.MULTILINE)
_RESOLUTION_HINT_RE = re.compile(r"^Resolution Hint:\s*(.+)$", re.MULTILINE)
_DB_CONSTRAINT_RE = re.compile(r'unique constraint\s+"([^"]+)"')
_TB_SECTION_RE = re.compile(
    r"Python Traceback:\s*\n(.*?)(?:\n\s*\nDatabase Error:|\n\s*\nHTTP Status:)",
    re.DOTALL,
)
_TB_FINAL_EXC_RE = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?([A-Za-z_]\w*Error|[A-Za-z_]\w*Exception):\s*(.+)$")

# Normalization patterns for Section 6.2 (no hardcoded exception class)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_SESSION_ID_RE = re.compile(r"Session ID:\s*\S+", re.IGNORECASE)
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_LINE_NUM_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_RECORD_KEY_RE = re.compile(r"\bTest_Record_\d+\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ParsedLogRecord:
    """Single parsed failure log record."""

    source_file: str
    file_path: str
    record_index_in_file: int
    source_id: str
    bug_id: str
    execution_id: str
    testcase_id: str
    timestamp: str | None
    module: str
    user_action: str
    exception_class: str
    traceback_exception_class: str | None
    raw_error_message: str
    normalized_message: str
    database_constraint: str | None
    http_status: str | None
    resolution_hint: str
    raw_record: str


@dataclass(slots=True)
class ParsedLogDataset:
    """All parsed failure log records across failure_logs/logs_*.txt."""

    records: list[ParsedLogRecord]
    skipped_empty_blocks: int
    files_processed: list[str]

    def signature_pairs(self) -> set[tuple[str, str]]:
        return {(r.exception_class, r.module) for r in self.records}


def _resolve_logs_dir(dataset_dir: Path | None = None) -> Path:
    if dataset_dir is None:
        load_dotenv(PROJECT_ROOT / ".env")
        raw = Path(os.getenv("DATASET_DIR", "./dataset"))
        base = raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()
    else:
        base = dataset_dir.resolve()
    return base / "unstructured" / "failure_logs"


def normalize_error_message(message: str) -> str:
    """Remove dynamic tokens (UUIDs, timestamps, record keys, line numbers)."""
    cleaned = _SESSION_ID_RE.sub("Session ID: <ID>", message)
    cleaned = _UUID_RE.sub("<UUID>", cleaned)
    cleaned = _ISO_TS_RE.sub("<TIMESTAMP>", cleaned)
    cleaned = _RECORD_KEY_RE.sub("<RECORD_KEY>", cleaned)
    cleaned = _LINE_NUM_RE.sub("line <N>", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned.rstrip(".")


def _extract_traceback_exception(block: str) -> tuple[str | None, str]:
    tb_match = _TB_SECTION_RE.search(block)
    if tb_match:
        lines = [ln.strip() for ln in tb_match.group(1).splitlines() if ln.strip()]
        for line in reversed(lines):
            exc_match = _TB_FINAL_EXC_RE.match(line)
            if exc_match:
                return exc_match.group(1).strip(), exc_match.group(2).strip()
    # Fallback scan across all lines if section layout differs
    for line in reversed(block.splitlines()):
        exc_match = _TB_FINAL_EXC_RE.match(line.strip())
        if exc_match:
            return exc_match.group(1).strip(), exc_match.group(2).strip()
    return None, ""


def _extract_required(pattern: re.Pattern[str], block: str, field_name: str, source_id: str) -> str:
    match = pattern.search(block)
    if not match:
        raise ValueError(f"Missing required field '{field_name}' in {source_id}")
    return match.group(1).strip()


def _parse_block(
    block_text: str,
    file_name: str,
    file_stem: str,
    rel_file_path: str,
    record_idx: int,
) -> ParsedLogRecord:
    source_id = f"{file_stem}:record_{record_idx:06d}"

    header_match = _HEADER_RE.search(block_text)
    if not header_match:
        raise ValueError(f"Malformed header in {source_id}")
    bug_id, execution_id, testcase_id = (g.strip() for g in header_match.groups())

    ts_match = _TIMESTAMP_RE.search(block_text)
    timestamp = ts_match.group(1).strip() if ts_match else None

    module = _extract_required(_MODULE_RE, block_text, "Module", source_id)
    user_action = _extract_required(_USER_ACTION_RE, block_text, "User Action", source_id)
    resolution_hint = _extract_required(_RESOLUTION_HINT_RE, block_text, "Resolution Hint", source_id)

    http_match = _HTTP_STATUS_RE.search(block_text)
    http_status = http_match.group(1).strip() if http_match else None

    db_match = _DB_CONSTRAINT_RE.search(block_text)
    database_constraint = db_match.group(1).strip() if db_match else None

    exc_line_match = _EXCEPTION_RE.search(block_text)
    tb_exc_class, raw_error_msg = _extract_traceback_exception(block_text)

    if exc_line_match:
        exception_class = exc_line_match.group(1).strip()
    elif tb_exc_class:
        exception_class = tb_exc_class
    else:
        raise ValueError(f"Missing exception class in {source_id}")

    # Cross-check Exception: line against final traceback line
    if tb_exc_class and tb_exc_class != exception_class:
        raise ValueError(
            f"Exception mismatch in {source_id}: Exception='{exception_class}' vs Traceback='{tb_exc_class}'"
        )

    normalized_message = normalize_error_message(raw_error_msg or exception_class)

    return ParsedLogRecord(
        source_file=file_name,
        file_path=rel_file_path,
        record_index_in_file=record_idx,
        source_id=source_id,
        bug_id=bug_id,
        execution_id=execution_id,
        testcase_id=testcase_id,
        timestamp=timestamp,
        module=module,
        user_action=user_action,
        exception_class=exception_class,
        traceback_exception_class=tb_exc_class,
        raw_error_message=raw_error_msg,
        normalized_message=normalized_message,
        database_constraint=database_constraint,
        http_status=http_status,
        resolution_hint=resolution_hint,
        raw_record=block_text,
    )


def parse_failure_logs(dataset_dir: Path | None = None) -> ParsedLogDataset:
    """Parse all failure_logs/logs_*.txt files into ParsedLogRecord objects."""
    logs_dir = _resolve_logs_dir(dataset_dir)
    if not logs_dir.exists():
        raise FileNotFoundError(f"Failure logs directory not found: {logs_dir}")

    log_files = sorted(logs_dir.glob("logs_*.txt"))
    if not log_files:
        raise FileNotFoundError(f"No logs_*.txt files found in {logs_dir}")

    records: list[ParsedLogRecord] = []
    skipped_empty_blocks = 0
    files_processed: list[str] = []

    for path in log_files:
        files_processed.append(path.name)
        text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        rel_path = f"failure_logs/{path.name}"
        per_file_idx = 0

        for raw_block in text.split(BLOCK_SEPARATOR):
            block = raw_block.strip()
            if not block or "Bug ID:" not in block:
                skipped_empty_blocks += 1
                continue
            per_file_idx += 1
            records.append(
                _parse_block(
                    block_text=block,
                    file_name=path.name,
                    file_stem=path.stem,
                    rel_file_path=rel_path,
                    record_idx=per_file_idx,
                )
            )

    return ParsedLogDataset(
        records=records,
        skipped_empty_blocks=skipped_empty_blocks,
        files_processed=files_processed,
    )


def main() -> int:
    from collections import Counter
    import psutil

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    dataset = parse_failure_logs()
    rss_after = proc.memory_info().rss / (1024 * 1024)

    sig_pairs = sorted(dataset.signature_pairs())
    distinct_bugs = len({r.bug_id for r in dataset.records})
    distinct_triples = len({(r.bug_id, r.execution_id, r.testcase_id) for r in dataset.records})
    http_counts = dict(sorted(Counter(r.http_status for r in dataset.records).items()))

    print("=== Log Parser Test Run ===")
    print(f"Files processed ({len(dataset.files_processed)}): {dataset.files_processed}")
    print(f"Parsed records: {len(dataset.records)}")
    print(f"Skipped empty/no-Bug-ID blocks: {dataset.skipped_empty_blocks}")
    print(f"Distinct (exception_class, module) pairs: {len(sig_pairs)}")
    print(f"Distinct normalized messages: {len({r.normalized_message for r in dataset.records})}")
    print(f"Distinct Bug IDs: {distinct_bugs}")
    print(f"Distinct (bug, execution, testcase) triples: {distinct_triples}")
    print(f"HTTP status distribution: {http_counts}")
    print(f"Process RSS: before={rss_before:.1f} MB, after={rss_after:.1f} MB")

    if len(sig_pairs) != 20:
        print(f"ERROR: Expected 20 distinct ErrorSignature pairs per Section 6.2, got {len(sig_pairs)}")
        return 1

    sample = dataset.records[0]
    print(
        "Sample record:",
        {
            "source_id": sample.source_id,
            "file_path": sample.file_path,
            "bug_id": sample.bug_id,
            "execution_id": sample.execution_id,
            "testcase_id": sample.testcase_id,
            "module": sample.module,
            "exception_class": sample.exception_class,
            "normalized_message": sample.normalized_message,
            "database_constraint": sample.database_constraint,
            "http_status": sample.http_status,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
