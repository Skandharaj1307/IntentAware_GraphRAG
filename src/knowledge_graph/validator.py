"""Validate CSV/log integrity, conflict rules, descriptions, and KG constraints."""

from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.ingestion.csv_parser import ParsedCSVDataset
from src.ingestion.log_parser import ParsedLogDataset
from src.knowledge_graph.entity_registry import (
    EntityRegistry,
    canonical_defect_name,
    canonical_error_signature_name,
    canonical_module_name,
    canonical_requirement_name,
    srs_source_id,
)
from src.knowledge_graph.ontology import (
    ALLOWED_RELATIONSHIPS,
    EntityType,
    RelationshipType,
)
from src.knowledge_graph.structured_extractor import (
    ExtractedKG,
    LogCheckDecision,
    SrsObjectLinkPolicy,
    SrsObjectLinkProposal,
    _load_embedding_tokenizer,
    srs_object_module_context,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_COLUMNS = [
    "source_file",
    "source_id",
    "record_id",
    "validation_type",
    "field",
    "observed_value",
    "expected_value",
    "confidence",
    "resolution",
]

_PLACEHOLDER_RE = re.compile(r"\{[^}]+\}")
_BAD_LITERAL_RE = re.compile(r"\b(?:None|nan|NaN|null)\b")


@dataclass(slots=True)
class ValidationIssue:
    """Single row in processed/validation_report.csv."""

    source_file: str
    source_id: str
    record_id: str
    validation_type: str
    field: str
    observed_value: str
    expected_value: str
    confidence: str
    resolution: str

    def as_row(self) -> list[str]:
        return [
            self.source_file,
            self.source_id,
            self.record_id,
            self.validation_type,
            self.field,
            self.observed_value,
            self.expected_value,
            self.confidence,
            self.resolution,
        ]


@dataclass
class SourceValidationResult:
    """Outputs of pre-extraction CSV & failure log validation."""

    issues: list[ValidationIssue] = field(default_factory=list)
    log_checks: dict[str, LogCheckDecision] = field(default_factory=dict)
    signature_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    total_logs: int = 0
    matched_logs: int = 0
    conflicting_logs: int = 0
    conflicts_by_type: dict[str, int] = field(default_factory=dict)
    missing_references: int = 0


@dataclass
class KGValidationResult:
    """Combined source + KG + description + chunk validation report."""

    source_validation: SourceValidationResult
    kg_issues: list[ValidationIssue] = field(default_factory=list)
    description_over_limit: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def all_issues(self) -> list[ValidationIssue]:
        return [*self.source_validation.issues, *self.kg_issues]

    @property
    def has_fatal_kg_errors(self) -> bool:
        return bool(self.kg_issues)


def validate_sources(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    registry: EntityRegistry,
) -> SourceValidationResult:
    """Check CSV PK/FK/link consistency and cross-check every failure log against CSV."""
    issues: list[ValidationIssue] = []
    missing_refs = 0

    # 1. Primary key uniqueness
    seen_tc: set[str] = set()
    tc_by_id = {}
    for rec in csv_data.testcases:
        if rec.record_id in seen_tc:
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"testcases:{rec.record_id}",
                    rec.record_id,
                    "duplicate_primary_key",
                    "test_case_id",
                    rec.record_id,
                    "unique",
                    "low",
                    "flagged_duplicate_pk",
                )
            )
        seen_tc.add(rec.record_id)
        tc_by_id[rec.record_id] = rec

    seen_ex: set[str] = set()
    ex_by_id = {}
    for rec in csv_data.test_executions:
        if rec.record_id in seen_ex:
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"test_execution:{rec.record_id}",
                    rec.record_id,
                    "duplicate_primary_key",
                    "execution_id",
                    rec.record_id,
                    "unique",
                    "low",
                    "flagged_duplicate_pk",
                )
            )
        seen_ex.add(rec.record_id)
        ex_by_id[rec.record_id] = rec

        tc_id = rec.fields.get("testcase_id") or ""
        if tc_id not in tc_by_id:
            missing_refs += 1
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"test_execution:{rec.record_id}",
                    rec.record_id,
                    "missing_foreign_key",
                    "test_case_id",
                    tc_id,
                    "existing TestCase",
                    "low",
                    "flagged_missing_fk",
                )
            )

    seen_def: set[str] = set()
    def_by_id = {}
    for rec in csv_data.defects:
        if rec.record_id in seen_def:
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"defects:{rec.record_id}",
                    rec.record_id,
                    "duplicate_primary_key",
                    "defect_id",
                    rec.record_id,
                    "unique",
                    "low",
                    "flagged_duplicate_pk",
                )
            )
        seen_def.add(rec.record_id)
        def_by_id[rec.record_id] = rec

        linked_ex = rec.fields.get("linked_execution_id") or ""
        linked_tc = rec.fields.get("linked_testcase_id") or ""
        if linked_ex not in ex_by_id:
            missing_refs += 1
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"defects:{rec.record_id}",
                    rec.record_id,
                    "missing_foreign_key",
                    "linked_execution",
                    linked_ex,
                    "existing TestExecution",
                    "low",
                    "flagged_missing_fk",
                )
            )
        if linked_tc not in tc_by_id:
            missing_refs += 1
            issues.append(
                ValidationIssue(
                    rec.source_file,
                    f"defects:{rec.record_id}",
                    rec.record_id,
                    "missing_foreign_key",
                    "linked_test_case",
                    linked_tc,
                    "existing TestCase",
                    "low",
                    "flagged_missing_fk",
                )
            )
        if linked_ex in ex_by_id:
            ex_tc = ex_by_id[linked_ex].fields.get("testcase_id") or ""
            if ex_tc != linked_tc:
                issues.append(
                    ValidationIssue(
                        rec.source_file,
                        f"defects:{rec.record_id}",
                        rec.record_id,
                        "defect_execution_testcase_mismatch",
                        "linked_test_case",
                        linked_tc,
                        ex_tc,
                        "low",
                        "flagged_csv_inconsistency",
                    )
                )

    # 2. Failure log validation (Section 10.1 & 10.2)
    log_checks: dict[str, LogCheckDecision] = {}
    conflicts_by_type: Counter[str] = Counter()
    sig_validated: Counter[str] = Counter()
    sig_conflict: Counter[str] = Counter()
    sig_defects: dict[str, set[str]] = defaultdict(set)
    matched_logs = 0
    conflicting_logs = 0

    for log_rec in log_data.records:
        sig_name = canonical_error_signature_name(log_rec.exception_class, log_rec.module)
        defect_rec = def_by_id.get(log_rec.bug_id)
        reasons: list[str] = []

        if defect_rec is None:
            missing_refs += 1
            conflicts_by_type["log_missing_defect"] += 1
            reasons.append("bug_not_in_csv")
            issues.append(
                ValidationIssue(
                    log_rec.file_path,
                    log_rec.source_id,
                    log_rec.bug_id,
                    "log_missing_defect",
                    "bug_id",
                    log_rec.bug_id,
                    "existing Defect in defects.csv",
                    "low",
                    "kept_chunk_only_no_has_signature",
                )
            )
        else:
            csv_exec = defect_rec.fields.get("linked_execution_id") or ""
            csv_tc = defect_rec.fields.get("linked_testcase_id") or ""
            if log_rec.execution_id != csv_exec:
                conflicts_by_type["log_execution_mismatch"] += 1
                reasons.append(f"exec {log_rec.execution_id}!={csv_exec}")
                issues.append(
                    ValidationIssue(
                        log_rec.file_path,
                        log_rec.source_id,
                        log_rec.bug_id,
                        "log_execution_mismatch",
                        "execution_id",
                        log_rec.execution_id,
                        csv_exec,
                        "low",
                        "kept_chunk_only_no_has_signature",
                    )
                )
            if log_rec.testcase_id != csv_tc:
                conflicts_by_type["log_testcase_mismatch"] += 1
                reasons.append(f"tc {log_rec.testcase_id}!={csv_tc}")
                issues.append(
                    ValidationIssue(
                        log_rec.file_path,
                        log_rec.source_id,
                        log_rec.bug_id,
                        "log_testcase_mismatch",
                        "testcase_id",
                        log_rec.testcase_id,
                        csv_tc,
                        "low",
                        "kept_chunk_only_no_has_signature",
                    )
                )

            tc_rec = tc_by_id.get(csv_tc)
            csv_tc_module = (tc_rec.fields.get("module") or "") if tc_rec is not None else ""
            if tc_rec is None:
                missing_refs += 1
                conflicts_by_type["log_missing_testcase"] += 1
                reasons.append("linked_tc_missing")
            elif log_rec.module != csv_tc_module:
                conflicts_by_type["log_module_mismatch"] += 1
                reasons.append(f"module {log_rec.module}!={csv_tc_module}")
                issues.append(
                    ValidationIssue(
                        log_rec.file_path,
                        log_rec.source_id,
                        log_rec.bug_id,
                        "log_module_mismatch",
                        "module",
                        log_rec.module,
                        csv_tc_module,
                        "low",
                        "kept_chunk_only_no_has_signature",
                    )
                )

        if reasons:
            conflicting_logs += 1
            sig_conflict[sig_name] += 1
            log_checks[log_rec.source_id] = LogCheckDecision(
                matched=False,
                status_label=f"CONFLICT: {'; '.join(reasons)}",
            )
        else:
            matched_logs += 1
            sig_validated[sig_name] += 1
            sig_defects[sig_name].add(log_rec.bug_id)
            log_checks[log_rec.source_id] = LogCheckDecision(
                matched=True,
                status_label="MATCHED",
            )

    signature_stats: dict[str, dict[str, int]] = {}
    for sig_ent in registry.by_type(EntityType.ERROR_SIGNATURE):
        sname = sig_ent.entity_name
        signature_stats[sname] = {
            "n_validated": sig_validated.get(sname, 0),
            "n_conflict": sig_conflict.get(sname, 0),
            "n_defects": len(sig_defects.get(sname, set())),
        }

    registry.apply_error_signature_validation(signature_stats)

    return SourceValidationResult(
        issues=issues,
        log_checks=log_checks,
        signature_stats=signature_stats,
        total_logs=len(log_data.records),
        matched_logs=matched_logs,
        conflicting_logs=conflicting_logs,
        conflicts_by_type=dict(sorted(conflicts_by_type.items())),
        missing_references=missing_refs,
    )


def _recompute_expected_counts(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    source_val: SourceValidationResult,
) -> dict[str, dict[str, int]]:
    """Independently recompute shared entity counts from raw parsed records for Section 7.7."""
    tc_module = {r.record_id: (r.fields.get("module") or "") for r in csv_data.testcases}

    mod_features: dict[str, set[str]] = defaultdict(set)
    mod_tcs: Counter[str] = Counter()
    mod_execs: Counter[str] = Counter()
    mod_defs: Counter[str] = Counter()
    mod_logs: Counter[str] = Counter()

    for r in csv_data.testcases:
        m = r.fields.get("module") or ""
        f = r.fields.get("feature") or ""
        mod_features[m].add(f)
        mod_tcs[m] += 1
    for r in csv_data.test_executions:
        m = tc_module.get(r.fields.get("testcase_id") or "")
        if m:
            mod_execs[m] += 1
    for r in csv_data.defects:
        m = r.fields.get("module") or ""
        if m:
            mod_defs[m] += 1
    for r in log_data.records:
        mod_logs[r.module] += 1

    expected_modules = {
        f"Module {m}": {
            "n_features": len(mod_features[m]),
            "n_testcases": mod_tcs[m],
            "n_executions": mod_execs[m],
            "n_defects": mod_defs[m],
            "n_log_records": mod_logs[m],
        }
        for m in mod_tcs
    }
    return expected_modules


def validate_extracted_kg(
    kg: ExtractedKG,
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    registry: EntityRegistry,
    source_validation: SourceValidationResult,
) -> KGValidationResult:
    """Validate entities, relationships, descriptions (Section 7.7), and chunks (Section 8.4)."""
    kg_issues: list[ValidationIssue] = []
    desc_over_limit: list[tuple[str, int, int]] = []

    chunk_ids = {c.source_id for c in kg.chunks}
    if len(chunk_ids) != len(kg.chunks):
        kg_issues.append(
            ValidationIssue(
                "chunks",
                "chunks",
                "chunks",
                "duplicate_chunk_source_id",
                "source_id",
                str(len(kg.chunks)),
                str(len(chunk_ids)),
                "low",
                "fatal_kg_error",
            )
        )

    entity_by_name: dict[str, EntityType] = {}
    expected_mod_counts = _recompute_expected_counts(csv_data, log_data, source_validation)

    for ent in kg.entities:
        if ent.entity_name in entity_by_name:
            kg_issues.append(
                ValidationIssue(
                    ",".join(ent.file_paths),
                    ",".join(ent.source_ids[:1]),
                    ent.entity_name,
                    "duplicate_entity",
                    "entity_name",
                    ent.entity_name,
                    "unique",
                    "low",
                    "fatal_kg_error",
                )
            )
        entity_by_name[ent.entity_name] = ent.entity_type

        if not ent.source_ids or any(sid not in chunk_ids for sid in ent.source_ids):
            missing = [sid for sid in ent.source_ids if sid not in chunk_ids]
            kg_issues.append(
                ValidationIssue(
                    ",".join(ent.file_paths),
                    ",".join(ent.source_ids[:1]),
                    ent.entity_name,
                    "missing_entity_evidence",
                    "source_id",
                    ",".join(missing) or "<empty>",
                    "existing chunk source_id",
                    "low",
                    "fatal_kg_error",
                )
            )

        desc = ent.description
        if not desc or not desc.startswith(ent.entity_name):
            kg_issues.append(
                ValidationIssue(
                    ",".join(ent.file_paths),
                    ",".join(ent.source_ids[:1]),
                    ent.entity_name,
                    "description_prefix_error",
                    "description",
                    desc[:80],
                    f"starts with '{ent.entity_name}'",
                    "low",
                    "fatal_kg_error",
                )
            )

        if _PLACEHOLDER_RE.search(desc) or _BAD_LITERAL_RE.search(desc):
            kg_issues.append(
                ValidationIssue(
                    ",".join(ent.file_paths),
                    ",".join(ent.source_ids[:1]),
                    ent.entity_name,
                    "description_placeholder_or_null",
                    "description",
                    desc[:120],
                    "no unresolved placeholders or None/nan/null",
                    "low",
                    "fatal_kg_error",
                )
            )

        max_chars = 800 if ent.entity_type == EntityType.TEST_CASE else 600
        if len(desc) > max_chars:
            desc_over_limit.append((ent.entity_name, len(desc), max_chars))
            kg_issues.append(
                ValidationIssue(
                    ",".join(ent.file_paths),
                    ",".join(ent.source_ids[:1]),
                    ent.entity_name,
                    "description_over_limit",
                    "description_length",
                    str(len(desc)),
                    f"<= {max_chars}",
                    "low",
                    "reported_without_truncation",
                )
            )

        # Recompute and verify count claims on Module and ErrorSignature descriptions
        if ent.entity_type == EntityType.MODULE and ent.entity_name in expected_mod_counts:
            exp = expected_mod_counts[ent.entity_name]
            expected_phrase = (
                f"{exp['n_features']} features, {exp['n_testcases']} test cases, "
                f"{exp['n_executions']} test executions and {exp['n_defects']} defects for it, "
                f"and {exp['n_log_records']} failure log records mention it."
            )
            if expected_phrase not in desc:
                kg_issues.append(
                    ValidationIssue(
                        ",".join(ent.file_paths),
                        ",".join(ent.source_ids[:1]),
                        ent.entity_name,
                        "count_claim_mismatch",
                        "description",
                        desc,
                        expected_phrase,
                        "low",
                        "fatal_kg_error",
                    )
                )
        elif ent.entity_type == EntityType.ERROR_SIGNATURE:
            exp_sig = source_validation.signature_stats.get(ent.entity_name, {})
            n_val = exp_sig.get("n_validated", -1)
            n_conf = exp_sig.get("n_conflict", -1)
            n_def = exp_sig.get("n_defects", -1)
            if (
                f"{n_val} of these records agree" not in desc
                or f"and {n_conf} conflict" not in desc
                or f"{n_def} defects are linked" not in desc
            ):
                kg_issues.append(
                    ValidationIssue(
                        ",".join(ent.file_paths),
                        ",".join(ent.source_ids[:1]),
                        ent.entity_name,
                        "signature_count_mismatch",
                        "description",
                        desc,
                        f"validated={n_val}, conflict={n_conf}, defects={n_def}",
                        "low",
                        "fatal_kg_error",
                    )
                )

    for rel in kg.relationships:
        if rel.src_id not in entity_by_name or rel.tgt_id not in entity_by_name:
            kg_issues.append(
                ValidationIssue(
                    ",".join(rel.file_paths),
                    ",".join(rel.source_ids[:1]),
                    f"{rel.src_id}->{rel.tgt_id}",
                    "missing_relationship_endpoint",
                    "src_id/tgt_id",
                    f"{rel.src_id} -> {rel.tgt_id}",
                    "existing entities",
                    "low",
                    "fatal_kg_error",
                )
            )
        if (rel.src_type, rel.rel_type, rel.tgt_type) not in ALLOWED_RELATIONSHIPS:
            kg_issues.append(
                ValidationIssue(
                    ",".join(rel.file_paths),
                    ",".join(rel.source_ids[:1]),
                    f"{rel.src_id}->{rel.tgt_id}",
                    "disallowed_relationship_type",
                    "rel_type",
                    rel.rel_type.value,
                    "allowed ontology triple",
                    "low",
                    "fatal_kg_error",
                )
            )
        if any(sid not in chunk_ids for sid in rel.source_ids) or not rel.source_ids:
            kg_issues.append(
                ValidationIssue(
                    ",".join(rel.file_paths),
                    ",".join(rel.source_ids[:1]),
                    f"{rel.src_id}->{rel.tgt_id}",
                    "missing_relationship_evidence",
                    "source_id",
                    ",".join(rel.source_ids),
                    "existing chunk source_id",
                    "low",
                    "fatal_kg_error",
                )
            )
        # Ensure no HAS_SIGNATURE originates from a conflicting log
        if rel.rel_type.value == "HAS_SIGNATURE":
            bad_sids = [
                sid
                for sid in rel.source_ids
                if not (source_validation.log_checks.get(sid) and source_validation.log_checks[sid].matched)
            ]
            if bad_sids:
                kg_issues.append(
                    ValidationIssue(
                        ",".join(rel.file_paths),
                        bad_sids[0],
                        f"{rel.src_id}->{rel.tgt_id}",
                        "conflicting_has_signature_edge",
                        "source_id",
                        ",".join(bad_sids),
                        "only matched logs",
                        "low",
                        "fatal_kg_error",
                    )
                )

    for sid, tok_count in kg.chunks_over_token_limit:
        kg_issues.append(
            ValidationIssue(
                "chunks",
                sid,
                sid,
                "chunk_over_token_limit",
                "token_count",
                str(tok_count),
                f"<= {kg.max_seq_len}",
                "low",
                "reported_without_truncation",
            )
        )

    return KGValidationResult(
        source_validation=source_validation,
        kg_issues=kg_issues,
        description_over_limit=desc_over_limit,
    )


def write_validation_report(
    issues: list[ValidationIssue],
    output_path: Path | None = None,
) -> Path:
    """Write validation issues to processed/validation_report.csv."""
    if output_path is None:
        load_dotenv(PROJECT_ROOT / ".env")
        proc_dir = Path(os.getenv("PROCESSED_DIR", "./processed"))
        if not proc_dir.is_absolute():
            proc_dir = (PROJECT_ROOT / proc_dir).resolve()
        output_path = proc_dir / "validation_report.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(REPORT_COLUMNS)
        for issue in issues:
            writer.writerow(issue.as_row())
    return output_path


def print_validation_summary(val: SourceValidationResult, kg_val: KGValidationResult | None = None) -> None:
    print(f"Total log records: {val.total_logs}")
    print(f"Matched log records: {val.matched_logs}")
    print(f"Conflicting log records: {val.conflicting_logs}")
    print(f"Conflicts by type: {val.conflicts_by_type}")
    print(f"Missing references: {val.missing_references}")
    if kg_val is not None:
        print(f"KG/Description/Chunk issues: {len(kg_val.kg_issues)}")
        print(f"Descriptions over limit: {len(kg_val.description_over_limit)}")


@dataclass(slots=True)
class OcrCheckDecision:
    """Validation outcome for a single screenshot OCR record."""

    triple_matched: bool
    id_check_label: str  # "MATCHED" or "CONFLICT: <reason>"
    module_check_label: str  # "MATCHED" | "MISMATCH" | "UNKNOWN"


@dataclass
class OcrValidationResult:
    """Outputs of read-only OCR-vs-CSV validation."""

    issues: list[ValidationIssue] = field(default_factory=list)
    ocr_checks: dict[str, OcrCheckDecision] = field(default_factory=dict)
    total_records: int = 0
    triple_matched_count: int = 0
    triple_conflicting_count: int = 0
    module_counts: dict[str, int] = field(default_factory=dict)
    conflicts_by_type: dict[str, int] = field(default_factory=dict)
    missing_references: int = 0


def validate_ocr_records(
    ocr_data: Any,
    csv_data: ParsedCSVDataset,
) -> OcrValidationResult:
    """Validate OCR (bug, execution, test_case) triples and module labels against CSVs (read-only)."""
    tc_by_id = {rec.record_id: rec for rec in csv_data.testcases}
    def_by_id = {rec.record_id: rec for rec in csv_data.defects}

    issues: list[ValidationIssue] = []
    ocr_checks: dict[str, OcrCheckDecision] = {}
    conflicts_by_type: Counter[str] = Counter()
    module_counts: Counter[str] = Counter()
    triple_matched_count = 0
    triple_conflicting_count = 0
    missing_refs = 0

    for rec in ocr_data.records:
        defect_rec = def_by_id.get(rec.bug_id)
        reasons: list[str] = []
        module_label = "UNKNOWN"

        if defect_rec is None:
            missing_refs += 1
            conflicts_by_type["ocr_missing_defect"] += 1
            reasons.append("bug_not_in_csv")
            issues.append(
                ValidationIssue(
                    rec.file_path,
                    rec.source_id,
                    rec.bug_id,
                    "ocr_missing_defect",
                    "bug_id",
                    rec.bug_id,
                    "existing Defect in defects.csv",
                    "low",
                    "chunk_only_ocr_workspace",
                )
            )
        else:
            csv_exec = defect_rec.fields.get("linked_execution_id") or ""
            csv_tc = defect_rec.fields.get("linked_testcase_id") or ""
            if rec.execution_id != csv_exec:
                conflicts_by_type["ocr_execution_mismatch"] += 1
                reasons.append(f"exec {rec.execution_id}!={csv_exec}")
                issues.append(
                    ValidationIssue(
                        rec.file_path,
                        rec.source_id,
                        rec.bug_id,
                        "ocr_execution_mismatch",
                        "execution_id",
                        rec.execution_id,
                        csv_exec,
                        "low",
                        "chunk_only_ocr_workspace",
                    )
                )
            if rec.test_case_id != csv_tc:
                conflicts_by_type["ocr_testcase_mismatch"] += 1
                reasons.append(f"tc {rec.test_case_id}!={csv_tc}")
                issues.append(
                    ValidationIssue(
                        rec.file_path,
                        rec.source_id,
                        rec.bug_id,
                        "ocr_testcase_mismatch",
                        "test_case_id",
                        rec.test_case_id,
                        csv_tc,
                        "low",
                        "chunk_only_ocr_workspace",
                    )
                )

            tc_rec = tc_by_id.get(csv_tc)
            if tc_rec is None:
                missing_refs += 1
                conflicts_by_type["ocr_missing_linked_testcase"] += 1
                module_label = "UNKNOWN"
            else:
                csv_tc_module = tc_rec.fields.get("module") or ""
                if not csv_tc_module:
                    module_label = "UNKNOWN"
                elif rec.module == csv_tc_module:
                    module_label = "MATCHED"
                else:
                    module_label = "MISMATCH"
                    conflicts_by_type["ocr_module_mismatch"] += 1
                    issues.append(
                        ValidationIssue(
                            rec.file_path,
                            rec.source_id,
                            rec.bug_id,
                            "ocr_module_mismatch",
                            "module",
                            rec.module,
                            csv_tc_module,
                            "low",
                            "chunk_only_ocr_workspace",
                        )
                    )

        module_counts[module_label] += 1
        if reasons:
            triple_conflicting_count += 1
            id_label = f"CONFLICT: {'; '.join(reasons)}"
            triple_matched = False
        else:
            triple_matched_count += 1
            id_label = "MATCHED"
            triple_matched = True

        ocr_checks[rec.source_id] = OcrCheckDecision(
            triple_matched=triple_matched,
            id_check_label=id_label,
            module_check_label=module_label,
        )

    return OcrValidationResult(
        issues=issues,
        ocr_checks=ocr_checks,
        total_records=len(ocr_data.records),
        triple_matched_count=triple_matched_count,
        triple_conflicting_count=triple_conflicting_count,
        module_counts=dict(sorted(module_counts.items())),
        conflicts_by_type=dict(sorted(conflicts_by_type.items())),
        missing_references=missing_refs,
    )


def write_ocr_validation_report(
    issues: list[ValidationIssue],
    output_path: Path | None = None,
) -> Path:
    """Write OCR validation issues to processed/ocr_validation_report.csv."""
    if output_path is None:
        load_dotenv(PROJECT_ROOT / ".env")
        proc_dir = Path(os.getenv("PROCESSED_DIR", "./processed"))
        if not proc_dir.is_absolute():
            proc_dir = (PROJECT_ROOT / proc_dir).resolve()
        output_path = proc_dir / "ocr_validation_report.csv"
    return write_validation_report(issues, output_path=output_path)


def print_ocr_validation_summary(res: OcrValidationResult) -> None:
    print(f"Total OCR records: {res.total_records}")
    print(f"Triple MATCHED: {res.triple_matched_count}")
    print(f"Triple CONFLICT: {res.triple_conflicting_count}")
    print(f"Module check counts: {res.module_counts}")
    print(f"Conflicts by type: {res.conflicts_by_type}")
    print(f"Missing references: {res.missing_references}")


@dataclass(slots=True)
class SrsValidationResult:
    expected_entity_counts: dict[str, int]
    expected_relationship_counts: dict[str, int]
    errors: list[str]
    fr_object_coverage_percent: float
    object_supernodes: dict[str, int]
    unlinked_by_design: dict[str, list[str]]
    requirements_without_object_links: list[str]
    descriptions_over_900: dict[str, int]

    def raise_for_errors(self) -> None:
        if self.errors:
            raise ValueError("SRS KG validation failed:\n  - " + "\n  - ".join(self.errors))


def _srs_expected_object_links(
    blocks: dict[str, list[dict[str, Any]]],
    vocabulary: dict[str, Any],
    module_map: dict[str, Any],
    policy: SrsObjectLinkPolicy,
) -> dict[tuple[str, str], set[tuple[str, str, bool]]]:
    """Derive accepted whole-phrase evidence independently from source fields."""
    fields_by_kind = {
        "fr": ("title", "requirement", "rationale", "preconditions", "acceptance_evidence"),
        "nfr": ("quality_attribute", "requirement"),
        "br": ("name", "mandatory_behavior"),
    }
    generic = {alias.casefold() for alias in vocabulary["generic_aliases"]["aliases"]}
    eligible = defaultdict(set)
    owners = defaultdict(list)
    requirement_modules, object_modules = srs_object_module_context(blocks, module_map, vocabulary)
    for entry in vocabulary["business_objects"]:
        name = entry["canonical_name"]
        phrases = {alias.casefold() for alias in [name, *entry["aliases"]]}
        ambiguous = generic | {alias.casefold() for alias in entry["ambiguous_aliases"]}
        for phrase in phrases:
            owners[phrase].append((name, phrase in ambiguous, entry.get("context_required", False)))
    pattern_by_phrase = {p: re.compile(rf"(?<!\w){re.escape(p)}(?!\w)", re.IGNORECASE) for p in owners}
    for kind, keys in fields_by_kind.items():
        for block in blocks[kind]:
            rid = block["id"]
            for key in keys:
                occurrences = [
                    (match.start(), match.end(), phrase, match.group())
                    for phrase, pattern in pattern_by_phrase.items()
                    for match in pattern.finditer(block.get(key, ""))
                ]
                for first, last, phrase, quote in occurrences:
                    if any(a <= first and last <= b and (a, b) != (first, last) for a, b, _, _ in occurrences):
                        continue
                    for name, ambiguous, context_required in owners[phrase]:
                        decision = policy.decide(
                            rid, name, ambiguous=ambiguous, context_required=context_required,
                            same_module=requirement_modules.get(rid) in object_modules[name],
                        )
                        if decision in {"direct", "module_match", "global_object", "approved_row"}:
                            eligible[rid, name].add((quote, decision, ambiguous or context_required))
    return dict(eligible)


def _srs_compare_counts(
    label: str,
    expected: Counter,
    actual: Counter,
    errors: list[str],
) -> None:
    if actual != expected:
        missing = list((expected - actual).elements())
        unexpected = list((actual - expected).elements())
        errors.append(
            f"{label} differ (expected {sum(expected.values())}, observed {sum(actual.values())}). "
            f"Missing ({len(missing)}): {missing[:5]}. Unexpected or duplicate ({len(unexpected)}): {unexpected[:5]}."
        )


def validate_srs_kg(
    kg: ExtractedKG,
    blocks: dict[str, list[dict[str, Any]]],
    module_map: dict[str, Any],
    process_map: dict[str, Any],
    vocabulary: dict[str, Any],
    proposals: Iterable[SrsObjectLinkProposal],
    policy: SrsObjectLinkPolicy,
    *,
    existing_module_names: set[str],
    data_version: str,
    model_name: str,
    max_seq_len: int,
) -> SrsValidationResult:
    """Compare the offline SRS graph against the parsed source and approved maps."""
    errors: list[str] = []
    requirements = {block["id"]: block for kind in ("fr", "nfr", "br") for block in blocks[kind]}
    frs = {block["id"]: block for block in blocks["fr"]}
    processes = {block["name"]: block for block in blocks["section_3_process"]}
    trace, = blocks["traceability_30_1"]
    object_links = _srs_expected_object_links(blocks, vocabulary, module_map, policy)
    if kg.srs_object_link_policy_sha256 != policy.sha256:
        errors.append("SRS graph object-link policy hash differs from the approved policy file")
    process_modules: dict[str, set[str]] = defaultdict(set)
    interpreted_edges = set()
    expected_edges = Counter()
    expected_evidence: dict[tuple[str, str, str], str] = {}
    mapped_by_design = set(process_map["not_stated"])

    _srs_compare_counts(
        "Process map entries",
        Counter((p["name"], p["id"], p["text"]) for p in processes.values()),
        Counter((p["name"], p["section"], p["text"]) for p in process_map["processes"]),
        errors,
    )
    row_by_link = {}
    for mapping in process_map["module_process_mappings"]:
        module, process = mapping["module"], mapping["process"]
        row = mapping["table_30_1"]
        row_number = row["row"]
        if not 1 <= row_number <= len(trace["rows"]) or {
            key: value for key, value in row.items() if key != "row"
        } != trace["rows"][row_number - 1]:
            errors.append(f"Process map has an invalid SRS Table 30.1 citation for {module} / {process}")
        if module in mapped_by_design or process not in processes:
            errors.append(f"Invalid process mapping for {module} / {process}")
        if mapping["basis"] not in {"stated", "interpreted"}:
            errors.append(f"Invalid basis for {module} / {process}")
        if (module, process) in row_by_link:
            errors.append(f"Duplicate module-to-process mapping for {module} / {process}")
        row_by_link[module, process] = mapping
        process_modules[module].add(process)
        key = (canonical_module_name(module), RelationshipType.PARTICIPATES_IN, f"BusinessProcess {process}")
        expected_edges[key] += 1
        expected_evidence[key] = f"Row {row_number}: {row['requirement_family']}"
        if mapping["basis"] == "interpreted":
            interpreted_edges.add(key)

    without_module: list[str] = []
    without_process: list[str] = []
    for rid, block in requirements.items():
        if rid not in frs:
            without_module.append(rid)
            without_process.append(rid)
            continue
        module = module_map["requirement_overrides"].get(rid, module_map["families"][block["family"]])
        if module is None:
            without_module.append(rid)
            without_process.append(rid)
            continue
        name = canonical_requirement_name(rid)
        expected_edges[name, RelationshipType.BELONGS_TO, canonical_module_name(module)] += 1
        supported = process_modules.get(module, set())
        if not supported:
            without_process.append(rid)
        for process in supported:
            mapping = row_by_link[module, process]
            row = mapping["table_30_1"]
            key = (name, RelationshipType.SUPPORTS, f"BusinessProcess {process}")
            expected_edges[key] += 1
            expected_evidence[key] = f"Row {row['row']}: {row['requirement_family']}"
            if mapping["basis"] == "interpreted":
                interpreted_edges.add(key)

    for rid, obj in object_links:
        expected_edges[canonical_requirement_name(rid), RelationshipType.INVOLVES, f"BusinessObject {obj}"] += 1
    expected_entities = Counter({
        **{(canonical_requirement_name(rid), EntityType.REQUIREMENT): 1 for rid in requirements},
        **{(f"BusinessProcess {name}", EntityType.BUSINESS_PROCESS): 1 for name in processes},
        **{(f"BusinessObject {obj}", EntityType.BUSINESS_OBJECT): 1 for _, obj in object_links},
    })
    _srs_compare_counts(
        "SRS entities", expected_entities,
        Counter((e.entity_name, e.entity_type) for e in kg.entities), errors,
    )
    _srs_compare_counts(
        "SRS relationships", expected_edges,
        Counter((r.src_id, r.rel_type, r.tgt_id) for r in kg.relationships), errors,
    )

    accepted = {}
    proposal_counts = Counter()
    for proposal in proposals:
        pair = (proposal.requirement_id, proposal.object)
        if proposal.matched_by == "llm" or proposal.approved:
            errors.append(f"Review decisions or LLM proposals are outside the Stage 4 graph build: {pair}")
        if proposal.is_accepted:
            proposal_counts[pair] += 1
            is_pending = proposal.status == "needs_review"
            expected_method = "ambiguous" if is_pending else "deterministic"
            if (
                proposal.status not in {"auto_accepted", "needs_review"}
                or proposal.matched_by != expected_method
                or (proposal.quote, proposal.policy_decision, is_pending) not in object_links.get(pair, set())
            ):
                errors.append(f"Invalid policy-accepted SRS quote for {pair}: {proposal.quote!r}")
            else:
                accepted[pair] = proposal.quote
    _srs_compare_counts("Accepted object proposals", Counter({k: 1 for k in object_links}), proposal_counts, errors)

    chunks = {c.source_id: c for c in kg.chunks}
    if len(chunks) != len(kg.chunks):
        errors.append("Duplicate SRS chunk source IDs")
    if kg.max_seq_len != max_seq_len:
        errors.append(f"SRS chunk limit differs from configuration: {kg.max_seq_len} vs {max_seq_len}")
    tokenizer = _load_embedding_tokenizer(model_name)
    for chunk in kg.chunks:
        if chunk.record_kind != "srs_document" or not chunk.source_id.startswith(f"srs_{data_version}:"):
            errors.append(f"Invalid SRS chunk kind or versioned source ID: {chunk.source_id}")
        tokens = len(tokenizer.encode(chunk.content, add_special_tokens=True, truncation=False, verbose=False))
        if tokens != chunk.token_count or not chunk.content.strip() or tokens > max_seq_len:
            errors.append(f"Invalid SRS chunk {chunk.source_id}: {tokens} measured tokens, {chunk.token_count} recorded, limit {max_seq_len}")

    endpoint_types = dict.fromkeys(existing_module_names, EntityType.MODULE)
    endpoint_types.update({e.entity_name: e.entity_type for e in kg.entities})
    for entity in kg.entities:
        if not entity.source_ids or set(entity.source_ids) - chunks.keys():
            errors.append(f"Entity is missing resolvable SRS evidence: {entity.entity_name}")
        if not entity.description.strip():
            errors.append(f"Entity has no description: {entity.entity_name}")
    for relationship in kg.relationships:
        src, rel, tgt = relationship.src_id, relationship.rel_type, relationship.tgt_id
        key = (src, rel, tgt)
        if (endpoint_types.get(src), endpoint_types.get(tgt)) != (relationship.src_type, relationship.tgt_type):
            errors.append(f"Invalid or missing relationship endpoint: {src} / {rel} / {tgt}")
        if (relationship.src_type, rel, relationship.tgt_type) not in ALLOWED_RELATIONSHIPS or src == tgt:
            errors.append(f"Invalid SRS relationship triple: {key}")
        source_ids = set(relationship.source_ids)
        if not source_ids or source_ids - chunks.keys():
            errors.append(f"Relationship is missing resolvable SRS evidence: {key}")
        rid = src.removeprefix("Requirement ")
        requirement_source = srs_source_id(data_version, rid)
        if relationship.src_type == EntityType.REQUIREMENT and requirement_source not in source_ids:
            errors.append(f"Relationship is missing its requirement evidence: {key}")
        if key in expected_evidence and not any(
            expected_evidence[key] in chunks[sid].content.splitlines()
            for sid in source_ids & chunks.keys()
        ):
            errors.append(f"Relationship is missing its Table 30.1 row evidence: {key}")
        if key in interpreted_edges and "interpretation of SRS table 30.1" not in relationship.description:
            errors.append(f"Relationship omits its interpreted basis: {key}")
        if rel == RelationshipType.INVOLVES:
            quote = accepted.get((rid, tgt.removeprefix("BusinessObject ")))
            evidence = chunks.get(requirement_source)
            if not quote or not evidence or quote not in evidence.content or f'"{quote}"' not in relationship.description:
                errors.append(f"Object edge lacks a policy-accepted proposal and evidence quote: {key}")

    linked_requirements = defaultdict(set)
    for relationship in kg.relationships:
        if relationship.rel_type == RelationshipType.INVOLVES:
            linked_requirements[relationship.tgt_id].add(relationship.src_id.removeprefix("Requirement "))
    for entity in kg.entities:
        if entity.entity_type == EntityType.BUSINESS_OBJECT and not linked_requirements.get(entity.entity_name):
            errors.append(f"Business object has zero linked requirements: {entity.entity_name}")
    linked_ids = set().union(*linked_requirements.values())
    fr_links = {name: len(ids & frs.keys()) for name, ids in sorted(linked_requirements.items())}
    return SrsValidationResult(
        expected_entity_counts=dict(Counter(kind.value for _, kind in expected_entities.elements())),
        expected_relationship_counts=dict(Counter(rel.value for _, rel, _ in expected_edges.elements())),
        errors=errors,
        fr_object_coverage_percent=100 * len(linked_ids & frs.keys()) / len(frs) if frs else 0.0,
        object_supernodes={name: n for name, n in fr_links.items() if n * 4 > len(frs)},
        unlinked_by_design={
            "without_module": sorted(without_module),
            "without_process": sorted(without_process),
        },
        requirements_without_object_links=sorted(requirements.keys() - linked_ids),
        descriptions_over_900={e.entity_name: len(e.description) for e in kg.entities if len(e.description) > 900},
    )


def main() -> int:
    import argparse
    from collections import Counter
    from src.ingestion.csv_parser import parse_csv_sources

    parser = argparse.ArgumentParser(description="PRISM Validator")
    parser.add_argument("--ocr", action="store_true", help="Validate OCR records only and write processed/ocr_validation_report.csv.")
    args = parser.parse_args()

    if args.ocr:
        from src.ingestion.ocr_parser import parse_ocr_records

        csv_data = parse_csv_sources()
        ocr_data = parse_ocr_records()
        ocr_val = validate_ocr_records(ocr_data, csv_data)
        report_path = write_ocr_validation_report(ocr_val.issues)
        print("=== OCR Validator Test Run ===")
        print_ocr_validation_summary(ocr_val)
        print(f"Report written: {report_path} (rows={len(ocr_val.issues)})")
        return 0

    from src.ingestion.log_parser import parse_failure_logs
    from src.knowledge_graph.entity_registry import build_entity_registry, select_pilot_slice
    from src.knowledge_graph.structured_extractor import extract_structured_kg

    csv_data = parse_csv_sources()
    log_data = parse_failure_logs()
    pilot_csv, pilot_logs, _ = select_pilot_slice(csv_data, log_data)
    registry = build_entity_registry(pilot_csv, pilot_logs)

    source_val = validate_sources(pilot_csv, pilot_logs, registry)
    kg = extract_structured_kg(
        pilot_csv,
        pilot_logs,
        registry,
        log_checks=source_val.log_checks,
        count_tokens=True,
    )
    kg_val = validate_extracted_kg(kg, pilot_csv, pilot_logs, registry, source_val)
    report_path = write_validation_report(kg_val.all_issues)

    print("=== Validator Test Run (Pilot Slice) ===")
    print_validation_summary(source_val, kg_val)
    rel_counts = dict(sorted(Counter(r.rel_type.value for r in kg.relationships).items()))
    print(f"Relationships by type (after validation): {rel_counts}")
    print(f"Report written: {report_path} (rows={len(kg_val.all_issues)})")

    sample_sig = next(e for e in kg.entities if e.entity_type == EntityType.ERROR_SIGNATURE)
    print(f"Sample validated ErrorSignature: {sample_sig.description}")
    sample_log_chunk = next(c for c in kg.chunks if c.record_kind == "failure_log")
    print("Sample log chunk header:\n" + "\n".join(sample_log_chunk.content.splitlines()[:5]))

    if kg_val.has_fatal_kg_errors:
        print("ERROR: Fatal KG validation issues found:", kg_val.kg_issues[:5])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
