"""Generate deterministic entity descriptions, typed relationships, and evidence chunks."""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.ingestion.csv_parser import ParsedCSVDataset, ParsedCSVRecord
from src.ingestion.log_parser import ParsedLogDataset, ParsedLogRecord
from src.knowledge_graph.entity_registry import (
    EntityRegistry,
    canonical_build_name,
    canonical_defect_name,
    canonical_environment_name,
    canonical_error_signature_name,
    canonical_execution_name,
    canonical_feature_name,
    canonical_module_name,
    canonical_requirement_name,
    canonical_testcase_name,
    srs_source_id,
)
from src.knowledge_graph.ontology import (
    EntityType,
    EvidenceChunk,
    KGEntity,
    KGRelationship,
    RelationshipType,
)


_WS_RE = re.compile(r"\s+")
ACCEPTANCE_CRITERIA_MAX_CHARS = 450


@dataclass(slots=True)
class LogCheckDecision:
    """Validation outcome for a single failure log record."""

    matched: bool
    status_label: str  # "MATCHED" or "CONFLICT: <reason>"


@dataclass(slots=True)
class ExtractedKG:
    """Complete deterministic intermediate KG before validation and LightRAG export."""

    entities: list[KGEntity]
    relationships: list[KGRelationship]
    chunks: list[EvidenceChunk]
    chunks_over_token_limit: list[tuple[str, int]]
    max_seq_len: int
    srs_object_link_policy_sha256: str | None = None


def truncate_at_word_boundary(text: str, max_chars: int) -> str:
    """Truncate text to at most max_chars on a word boundary with '...'."""
    cleaned = _WS_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    budget = max_chars - 3
    prefix = cleaned[:budget]
    last_space = prefix.rfind(" ")
    if last_space > 0:
        prefix = prefix[:last_space]
    prefix = prefix.rstrip(" ,;:-")
    if not prefix:
        prefix = cleaned[:budget]
    return f"{prefix}..."


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k}: {counts[k]}" for k in sorted(counts))


def _build_testcase_description(
    props: dict[str, Any],
    acceptance_criteria_cap: int = ACCEPTANCE_CRITERIA_MAX_CHARS,
) -> str:
    tc_id = props["test_case_id"]
    module = props["module"]
    feature = props["feature"]
    sentences: list[str] = [f"TestCase {tc_id} is a test case for {module} / {feature}."]

    if props.get("priority"):
        sentences.append(f"Priority: {props['priority']}.")

    ac = props.get("acceptance_criteria")
    if ac:
        ac_text = truncate_at_word_boundary(str(ac), acceptance_criteria_cap).rstrip(".")
        sentences.append(f"Acceptance criteria: {ac_text}.")

    if props.get("requirement_id"):
        sentences.append(f"It covers requirement {props['requirement_id']}.")

    if props.get("automation_framework"):
        sentences.append(f"Automation framework: {props['automation_framework']}.")

    if props.get("release"):
        sentences.append(f"Release: {props['release']}.")

    return " ".join(sentences)


def _build_execution_description(props: dict[str, Any]) -> str:
    exec_id = props["execution_id"]
    tc_id = props["testcase_id"]
    clauses = [f"TestExecution {exec_id} executed test case {tc_id}"]
    if props.get("build"):
        clauses.append(f"on build {props['build']}")
    env_name = canonical_environment_name(
        props.get("environment"),
        props.get("browser"),
        props.get("os"),
    )
    if env_name:
        clauses.append(f"in {env_name}")
    sentences = [" ".join(clauses) + "."]

    if props.get("status"):
        sentences.append(f"Status: {props['status']}.")
    if props.get("duration_seconds") is not None:
        sentences.append(f"Duration: {props['duration_seconds']}s.")

    exec_date = props.get("execution_date")
    tester = props.get("tester")
    if exec_date and tester:
        sentences.append(f"Executed on {exec_date} by {tester}.")
    elif exec_date:
        sentences.append(f"Executed on {exec_date}.")
    elif tester:
        sentences.append(f"Executed by {tester}.")

    return " ".join(sentences)


def _build_defect_description(
    props: dict[str, Any],
    free_text_max_chars: int,
) -> str:
    defect_id = props["defect_id"]
    sev = props.get("severity")
    btype = props.get("bug_type")
    prio = props.get("priority")

    lead_parts = [p for p in (sev, btype) if p]
    lead_desc = " ".join(lead_parts)
    if lead_desc:
        first = f"Defect {defect_id} is a {lead_desc} defect"
    else:
        first = f"Defect {defect_id} is a reported defect"
    if prio:
        first += f" with {prio} priority"
    sentences = [first + "."]

    if props.get("title"):
        title_t = truncate_at_word_boundary(str(props["title"]), free_text_max_chars).rstrip(".")
        sentences.append(f"Title: {title_t}.")

    loc_clauses: list[str] = []
    if props.get("linked_execution_id"):
        part = f"It was found in execution {props['linked_execution_id']}"
        if props.get("found_build"):
            part += f" and build {props['found_build']}"
        loc_clauses.append(part)
    elif props.get("found_build"):
        loc_clauses.append(f"It was found in build {props['found_build']}")

    if props.get("fixed_build"):
        if loc_clauses:
            loc_clauses.append(f"and fixed in build {props['fixed_build']}")
        else:
            loc_clauses.append(f"It was fixed in build {props['fixed_build']}")

    if loc_clauses:
        sentences.append(", ".join(loc_clauses) + ".")

    if props.get("fix_version"):
        sentences.append(f"Fix version: {props['fix_version']}.")

    if props.get("regression"):
        sentences.append(f"Regression: {props['regression']}.")

    if props.get("reported_root_cause"):
        rc_t = truncate_at_word_boundary(
            str(props["reported_root_cause"]), free_text_max_chars
        ).rstrip(".")
        sentences.append(f"Reported root cause: {rc_t}.")

    return " ".join(sentences)


def _build_module_description(props: dict[str, Any]) -> str:
    return (
        f"Module {props['name']} is an Odoo ERP module. The dataset records "
        f"{props['n_features']} features, {props['n_testcases']} test cases, "
        f"{props['n_executions']} test executions and {props['n_defects']} defects for it, "
        f"and {props['n_log_records']} failure log records mention it."
    )


def _build_feature_description(props: dict[str, Any]) -> str:
    return (
        f"Feature {props['module']} / {props['feature']} is functionality within the "
        f"{props['module']} module, covered by {props['n_testcases']} test cases."
    )


def _build_requirement_description(props: dict[str, Any]) -> str:
    sentences = [
        f"Requirement {props['requirement_id']} is covered by {props['n_testcases']} test cases."
    ]
    epics = props.get("epics") or []
    stories = props.get("stories") or []
    if epics:
        sentences.append(f"Epics: {', '.join(epics)}.")
    if stories:
        sentences.append(f"Stories: {', '.join(stories)}.")
    return " ".join(sentences)


def _build_build_description(props: dict[str, Any]) -> str:
    return (
        f"Build {props['build_id']} was used by {props['n_executions']} test executions. "
        f"{props['n_found']} defects were found in it and {props['n_fixed']} defects were fixed in it."
    )


def _build_environment_description(props: dict[str, Any]) -> str:
    sentences = [
        f"Environment {props['name']} was used by {props['n_executions']} test executions."
    ]
    status_counts = props.get("status_counts") or {}
    if status_counts:
        sentences.append(f"Status breakdown: {_format_counts(status_counts)}.")
    return " ".join(sentences)


def _build_error_signature_description(props: dict[str, Any]) -> str:
    sentences = [
        f"ErrorSignature {props['exception_class']} in {props['module']} groups "
        f"{props['n_log_records']} failure log records for the {props['module']} module "
        f"that report: \"{props['normalized_message']}\".",
        f"{props['n_validated']} of these records agree with the CSV defect, execution and "
        f"test-case links and {props['n_conflict']} conflict with them.",
        f"{props['n_defects']} defects are linked to this signature through validated records.",
    ]
    http_counts = props.get("http_status_counts") or {}
    if http_counts:
        sentences.append(f"HTTP statuses observed: {_format_counts(http_counts)}.")
    sentences.append("This is an observed error, not a confirmed root cause.")
    return " ".join(sentences)


def populate_entity_descriptions(
    registry: EntityRegistry,
    free_text_max_chars: int,
    acceptance_criteria_cap: int = ACCEPTANCE_CRITERIA_MAX_CHARS,
) -> list[KGEntity]:
    """Generate deterministic descriptions for every entity in the registry."""
    entities: list[KGEntity] = []
    for entity in registry.entities.values():
        p = entity.properties
        et = entity.entity_type
        if et == EntityType.TEST_CASE:
            desc = _build_testcase_description(p, acceptance_criteria_cap)
        elif et == EntityType.TEST_EXECUTION:
            desc = _build_execution_description(p)
        elif et == EntityType.DEFECT:
            desc = _build_defect_description(p, free_text_max_chars)
        elif et == EntityType.MODULE:
            desc = _build_module_description(p)
        elif et == EntityType.FEATURE:
            desc = _build_feature_description(p)
        elif et == EntityType.REQUIREMENT:
            desc = _build_requirement_description(p)
        elif et == EntityType.BUILD:
            desc = _build_build_description(p)
        elif et == EntityType.ENVIRONMENT:
            desc = _build_environment_description(p)
        elif et == EntityType.ERROR_SIGNATURE:
            desc = _build_error_signature_description(p)
        else:
            raise ValueError(f"Unsupported entity type: {et}")

        entity.description = desc
        entities.append(entity)
    return entities


def _add_relationship(
    rel_map: dict[tuple[str, RelationshipType, str], KGRelationship],
    *,
    src_id: str,
    src_type: EntityType,
    rel_type: RelationshipType,
    tgt_id: str,
    tgt_type: EntityType,
    description: str,
    keywords: list[str],
    source_id: str,
    file_path: str,
) -> None:
    key = (src_id, rel_type, tgt_id)
    existing = rel_map.get(key)
    if existing is None:
        rel_map[key] = KGRelationship(
            src_id=src_id,
            src_type=src_type,
            rel_type=rel_type,
            tgt_id=tgt_id,
            tgt_type=tgt_type,
            description=description,
            keywords=keywords,
            weight=1.0,
            source_ids=[source_id],
            file_paths=[file_path],
            confidence="high",
        )
        return

    if source_id not in existing.source_ids:
        existing.source_ids.append(source_id)
        existing.weight = float(len(existing.source_ids))
    if file_path not in existing.file_paths:
        existing.file_paths.append(file_path)


def build_relationships(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    registry: EntityRegistry,
    log_checks: dict[str, LogCheckDecision] | None = None,
) -> list[KGRelationship]:
    """Construct all deduplicated typed relationships allowed by the ontology."""
    rel_map: dict[tuple[str, RelationshipType, str], KGRelationship] = {}

    for rec in csv_data.testcases:
        f = rec.fields
        tc_id = rec.record_id.strip()
        tc_name = canonical_testcase_name(tc_id)
        module = (f.get("module") or "").strip()
        feature = (f.get("feature") or "").strip()
        mod_name = canonical_module_name(module)
        feat_name = canonical_feature_name(module, feature)
        source_id = f"testcases:{tc_id}"

        _add_relationship(
            rel_map,
            src_id=tc_name,
            src_type=EntityType.TEST_CASE,
            rel_type=RelationshipType.BELONGS_TO,
            tgt_id=mod_name,
            tgt_type=EntityType.MODULE,
            description=f"{tc_name} BELONGS_TO {mod_name} (TestCase belongs to Module {module}).",
            keywords=["BELONGS_TO", "TestCase", "Module", module],
            source_id=source_id,
            file_path=rec.source_file,
        )
        _add_relationship(
            rel_map,
            src_id=tc_name,
            src_type=EntityType.TEST_CASE,
            rel_type=RelationshipType.BELONGS_TO,
            tgt_id=feat_name,
            tgt_type=EntityType.FEATURE,
            description=f"{tc_name} BELONGS_TO {feat_name} (TestCase belongs to Feature).",
            keywords=["BELONGS_TO", "TestCase", "Feature", module],
            source_id=source_id,
            file_path=rec.source_file,
        )
        _add_relationship(
            rel_map,
            src_id=feat_name,
            src_type=EntityType.FEATURE,
            rel_type=RelationshipType.PART_OF,
            tgt_id=mod_name,
            tgt_type=EntityType.MODULE,
            description=f"{feat_name} PART_OF {mod_name} (Feature is part of Module {module}).",
            keywords=["PART_OF", "Feature", "Module", module],
            source_id=source_id,
            file_path=rec.source_file,
        )
        if f.get("requirement_id"):
            req_name = canonical_requirement_name(f["requirement_id"])  # type: ignore[arg-type]
            _add_relationship(
                rel_map,
                src_id=req_name,
                src_type=EntityType.REQUIREMENT,
                rel_type=RelationshipType.COVERED_BY,
                tgt_id=tc_name,
                tgt_type=EntityType.TEST_CASE,
                description=f"{req_name} COVERED_BY {tc_name} (Requirement is covered by TestCase).",
                keywords=["COVERED_BY", "Requirement", "TestCase"],
                source_id=source_id,
                file_path=rec.source_file,
            )

    for rec in csv_data.test_executions:
        f = rec.fields
        exec_id = rec.record_id.strip()
        exec_name = canonical_execution_name(exec_id)
        source_id = f"test_execution:{exec_id}"

        if f.get("testcase_id"):
            tc_name = canonical_testcase_name(f["testcase_id"])  # type: ignore[arg-type]
            if registry.get(tc_name) is not None:
                _add_relationship(
                    rel_map,
                    src_id=exec_name,
                    src_type=EntityType.TEST_EXECUTION,
                    rel_type=RelationshipType.EXECUTES,
                    tgt_id=tc_name,
                    tgt_type=EntityType.TEST_CASE,
                    description=f"{exec_name} EXECUTES {tc_name} (TestExecution executes TestCase).",
                    keywords=["EXECUTES", "TestExecution", "TestCase"],
                    source_id=source_id,
                    file_path=rec.source_file,
                )

        if f.get("build"):
            b_name = canonical_build_name(f["build"])  # type: ignore[arg-type]
            _add_relationship(
                rel_map,
                src_id=exec_name,
                src_type=EntityType.TEST_EXECUTION,
                rel_type=RelationshipType.USES_BUILD,
                tgt_id=b_name,
                tgt_type=EntityType.BUILD,
                description=f"{exec_name} USES_BUILD {b_name} (TestExecution used Build).",
                keywords=["USES_BUILD", "TestExecution", "Build"],
                source_id=source_id,
                file_path=rec.source_file,
            )

        env_name = canonical_environment_name(f.get("environment"), f.get("browser"), f.get("os"))
        if env_name:
            _add_relationship(
                rel_map,
                src_id=exec_name,
                src_type=EntityType.TEST_EXECUTION,
                rel_type=RelationshipType.RAN_ON,
                tgt_id=env_name,
                tgt_type=EntityType.ENVIRONMENT,
                description=f"{exec_name} RAN_ON {env_name} (TestExecution ran on Environment).",
                keywords=["RAN_ON", "TestExecution", "Environment"],
                source_id=source_id,
                file_path=rec.source_file,
            )

    for rec in csv_data.defects:
        f = rec.fields
        defect_id = rec.record_id.strip()
        defect_name = canonical_defect_name(defect_id)
        source_id = f"defects:{defect_id}"

        if f.get("linked_execution_id"):
            exec_name = canonical_execution_name(f["linked_execution_id"])  # type: ignore[arg-type]
            if registry.get(exec_name) is not None:
                _add_relationship(
                    rel_map,
                    src_id=defect_name,
                    src_type=EntityType.DEFECT,
                    rel_type=RelationshipType.FOUND_IN_EXECUTION,
                    tgt_id=exec_name,
                    tgt_type=EntityType.TEST_EXECUTION,
                    description=f"{defect_name} FOUND_IN_EXECUTION {exec_name} (Defect found in TestExecution).",
                    keywords=["FOUND_IN_EXECUTION", "Defect", "TestExecution"],
                    source_id=source_id,
                    file_path=rec.source_file,
                )

        if f.get("found_build"):
            fb_name = canonical_build_name(f["found_build"])  # type: ignore[arg-type]
            _add_relationship(
                rel_map,
                src_id=defect_name,
                src_type=EntityType.DEFECT,
                rel_type=RelationshipType.FOUND_IN_BUILD,
                tgt_id=fb_name,
                tgt_type=EntityType.BUILD,
                description=f"{defect_name} FOUND_IN_BUILD {fb_name} (Defect found in Build).",
                keywords=["FOUND_IN_BUILD", "Defect", "Build"],
                source_id=source_id,
                file_path=rec.source_file,
            )

        if f.get("fixed_build"):
            fxb_name = canonical_build_name(f["fixed_build"])  # type: ignore[arg-type]
            _add_relationship(
                rel_map,
                src_id=defect_name,
                src_type=EntityType.DEFECT,
                rel_type=RelationshipType.FIXED_IN_BUILD,
                tgt_id=fxb_name,
                tgt_type=EntityType.BUILD,
                description=f"{defect_name} FIXED_IN_BUILD {fxb_name} (Defect fixed in Build).",
                keywords=["FIXED_IN_BUILD", "Defect", "Build"],
                source_id=source_id,
                file_path=rec.source_file,
            )

    # Defect -> HAS_SIGNATURE -> ErrorSignature ONLY from validated log records (Section 6.2 & 10.2)
    if log_checks:
        for log_rec in log_data.records:
            decision = log_checks.get(log_rec.source_id)
            if decision is None or not decision.matched:
                continue
            defect_name = canonical_defect_name(log_rec.bug_id)
            sig_name = canonical_error_signature_name(log_rec.exception_class, log_rec.module)
            if registry.get(defect_name) is None or registry.get(sig_name) is None:
                continue
            _add_relationship(
                rel_map,
                src_id=defect_name,
                src_type=EntityType.DEFECT,
                rel_type=RelationshipType.HAS_SIGNATURE,
                tgt_id=sig_name,
                tgt_type=EntityType.ERROR_SIGNATURE,
                description=(
                    f"{defect_name} HAS_SIGNATURE {sig_name} "
                    f"(observed in validated failure log for module {log_rec.module})."
                ),
                keywords=["HAS_SIGNATURE", "Defect", "ErrorSignature", log_rec.exception_class, log_rec.module],
                source_id=log_rec.source_id,
                file_path=log_rec.file_path,
            )

    return list(rel_map.values())


def _render_csv_chunk(
    rec: ParsedCSVRecord,
    header_label: str,
    prefix: str,
    record_kind: str,
) -> EvidenceChunk:
    lines = [f"{header_label} {rec.record_id}"]
    lines.extend(f"{col}: {val}" for col, val in rec.raw.items())
    return EvidenceChunk(
        source_id=f"{prefix}:{rec.record_id}",
        file_path=rec.source_file,
        content="\n".join(lines),
        chunk_order_index=0,
        record_kind=record_kind,  # type: ignore[arg-type]
    )


def _render_log_chunk(
    rec: ParsedLogRecord,
    decision: LogCheckDecision | None,
) -> EvidenceChunk:
    status_text = decision.status_label if decision is not None else "PENDING_VALIDATION"
    http_text = rec.http_status or "unknown"
    header = (
        f"Failure log {rec.source_id} for {rec.bug_id} "
        f"(execution {rec.execution_id}, test case {rec.testcase_id}), module {rec.module}.\n"
        f"User action: {rec.user_action}\n"
        f"Exception: {rec.exception_class}: {rec.normalized_message}. HTTP status: {http_text}.\n"
        f"ID check against CSV: {status_text}\n"
        f"---\n"
    )
    return EvidenceChunk(
        source_id=rec.source_id,
        file_path=rec.file_path,
        content=header + rec.raw_record,
        chunk_order_index=0,
        record_kind="failure_log",
    )


def build_evidence_chunks(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    log_checks: dict[str, LogCheckDecision] | None = None,
) -> list[EvidenceChunk]:
    """Create evidence chunks for every parsed CSV row and every failure log record."""
    chunks: list[EvidenceChunk] = []
    for rec in csv_data.testcases:
        chunks.append(_render_csv_chunk(rec, "TestCase", "testcases", "testcase"))
    for rec in csv_data.test_executions:
        chunks.append(_render_csv_chunk(rec, "TestExecution", "test_execution", "test_execution"))
    for rec in csv_data.defects:
        chunks.append(_render_csv_chunk(rec, "Defect", "defects", "defect"))
    for log_rec in log_data.records:
        decision = log_checks.get(log_rec.source_id) if log_checks else None
        chunks.append(_render_log_chunk(log_rec, decision))
    return chunks


def _load_embedding_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def count_chunk_tokens(
    chunks: list[EvidenceChunk],
    model_name: str,
    max_seq_len: int,
) -> list[tuple[str, int]]:
    """Count BGE-M3 tokens for every chunk and return any exceeding max_seq_len."""
    tokenizer = _load_embedding_tokenizer(model_name)

    over_limit: list[tuple[str, int]] = []
    for chunk in chunks:
        toks = len(tokenizer.encode(chunk.content, add_special_tokens=False))
        chunk.token_count = toks
        if toks > max_seq_len:
            over_limit.append((chunk.source_id, toks))
    return over_limit


def extract_structured_kg(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    registry: EntityRegistry,
    log_checks: dict[str, LogCheckDecision] | None = None,
    *,
    count_tokens: bool = True,
) -> ExtractedKG:
    """Build all entity descriptions, relationships, and evidence chunks."""
    load_dotenv()
    free_text_max = int(os.getenv("DESCRIPTION_FREE_TEXT_MAX_CHARS", "200"))
    max_seq_len = int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512"))
    emb_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    entities = populate_entity_descriptions(registry, free_text_max_chars=free_text_max)
    relationships = build_relationships(csv_data, log_data, registry, log_checks=log_checks)
    chunks = build_evidence_chunks(csv_data, log_data, log_checks=log_checks)

    over_limit: list[tuple[str, int]] = []
    if count_tokens and chunks:
        over_limit = count_chunk_tokens(chunks, model_name=emb_model, max_seq_len=max_seq_len)

    return ExtractedKG(
        entities=entities,
        relationships=relationships,
        chunks=chunks,
        chunks_over_token_limit=over_limit,
        max_seq_len=max_seq_len,
    )


def build_ocr_chunk(
    rec: Any,
    decision: Any | None = None,
) -> EvidenceChunk:
    """Render one screenshot OCR record into a labeled evidence chunk (Section 5)."""
    warnings_text = "; ".join(rec.warning_messages) if rec.warning_messages else "none"
    errors_text = "; ".join(rec.error_messages) if rec.error_messages else "none"
    id_status = decision.id_check_label if decision is not None else "PENDING_VALIDATION"
    mod_status = decision.module_check_label if decision is not None else "UNKNOWN"

    header = (
        f"Screenshot OCR record {rec.source_id} (lower reliability) for {rec.bug_id} "
        f"(execution {rec.execution_id}, test case {rec.test_case_id}). "
        f"Module label: {rec.module}. Screen: {rec.screen_name}.\n"
        f"User action: {rec.user_action}\n"
        f"Warnings: {warnings_text}\n"
        f"Errors: {errors_text}\n"
        f"ID check against CSV: {id_status}\n"
        f"Module check against CSV: {mod_status}\n"
        f"---\n"
    )
    return EvidenceChunk(
        source_id=rec.source_id,
        file_path=rec.file_path,
        content=header + rec.raw_record,
        chunk_order_index=0,
        record_kind="screenshot_ocr",
    )


def extract_ocr_chunks(
    ocr_data: Any,
    ocr_checks: dict[str, Any] | None = None,
    *,
    count_tokens: bool = True,
) -> tuple[list[EvidenceChunk], list[tuple[str, int]], int]:
    """Build all OCR evidence chunks and count BGE-M3 tokens without truncating."""
    load_dotenv()
    max_seq_len = int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512"))
    emb_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    chunks = [
        build_ocr_chunk(rec, ocr_checks.get(rec.source_id) if ocr_checks else None)
        for rec in ocr_data.records
    ]
    over_limit: list[tuple[str, int]] = []
    if count_tokens and chunks:
        over_limit = count_chunk_tokens(chunks, model_name=emb_model, max_seq_len=max_seq_len)
    return chunks, over_limit, max_seq_len


# ---- Phase 3 SRS extraction ----

_SRS_FIELDS = {
    "fr": (
        ("Title", "title"),
        ("Requirement", "requirement"),
        ("Rationale", "rationale"),
        ("Preconditions", "preconditions"),
        ("Acceptance evidence", "acceptance_evidence"),
    ),
    "nfr": (("Quality attribute", "quality_attribute"), ("Requirement", "requirement")),
    "br": (("Rule name", "name"), ("Mandatory behavior", "mandatory_behavior")),
}
_SRS_LINK_KEYWORDS = {
    RelationshipType.BELONGS_TO: ["requirement", "module"],
    RelationshipType.SUPPORTS: ["business process", "traceability"],
    RelationshipType.PARTICIPATES_IN: ["module", "business process"],
    RelationshipType.INVOLVES: ["business object", "requirement"],
}


@dataclass(frozen=True, slots=True)
class SrsObjectLinkProposal:
    requirement_id: str
    object: str
    quote: str
    matched_by: str
    status: str
    approved: str = ""
    policy_decision: str = "default_reject"

    @property
    def is_accepted(self) -> bool:
        return self.policy_decision in {"direct", "module_match", "global_object", "approved_row"}


@dataclass(frozen=True, slots=True)
class SrsObjectLinkPolicy:
    sha256: str
    module_match: bool
    global_objects: frozenset[str]
    approve_rows: frozenset[tuple[str, str]]
    reject_objects: frozenset[str]

    @classmethod
    def load(cls, path: Path) -> "SrsObjectLinkPolicy":
        data = path.read_bytes()
        values = yaml.safe_load(data)
        if values["schema_version"] != "1.0" or values["default"] != "reject":
            raise ValueError("Unsupported SRS object link policy version or default")
        if type(values["module_match"]) is not bool:
            raise ValueError("SRS object link policy module_match must be a boolean")
        return cls(
            sha256=hashlib.sha256(data).hexdigest(),
            module_match=values["module_match"],
            global_objects=frozenset(values["global_objects"]),
            approve_rows=frozenset(
                (rid, name) for name, requirements in values["approve_rows"].items() for rid in requirements
            ),
            reject_objects=frozenset(values["reject_objects"]),
        )

    def decide(
        self, rid: str, name: str, *, ambiguous: bool, context_required: bool, same_module: bool
    ) -> str:
        if name in self.reject_objects:
            return "rejected_object"
        if context_required:
            return "module_match" if self.module_match and same_module else "context_reject"
        if not ambiguous:
            return "direct"
        if name in self.global_objects:
            return "global_object"
        if (rid, name) in self.approve_rows:
            return "approved_row"
        return "module_match" if self.module_match and same_module else "default_reject"


def srs_object_module_context(
    blocks: dict[str, list[dict[str, Any]]], module_map: dict[str, Any], vocabulary: dict[str, Any]
) -> tuple[dict[str, str | None], dict[str, set[str]]]:
    """Tie each parsed chapter to its modules through the FRs it defines and approved R4."""
    requirement_modules = {}
    chapter_modules: dict[int, set[str]] = defaultdict(set)
    for block in blocks["fr"]:
        rid = block["id"]
        module = module_map["requirement_overrides"].get(rid, module_map["families"][block["family"]])
        requirement_modules[rid] = module
        if module is not None:
            chapter_modules[block["chapter_number"]].add(module)
    modules_by_chapter = {chapter["id"]: chapter_modules[chapter["chapter_number"]] for chapter in blocks["chapter"]}
    object_modules = {
        entry["canonical_name"]: set().union(*(modules_by_chapter[cid] for cid in entry["chapters"]))
        for entry in vocabulary["business_objects"]
    }
    return requirement_modules, object_modules


def propose_srs_object_links(
    blocks: dict[str, list[dict[str, Any]]],
    vocabulary: dict[str, Any],
    module_map: dict[str, Any],
    policy: SrsObjectLinkPolicy,
) -> list[SrsObjectLinkProposal]:
    """Keep longest whole-phrase matches and apply the approved review policy."""
    aliases: dict[str, list[tuple[str, bool, bool]]] = defaultdict(list)
    generic_aliases = set(vocabulary["generic_aliases"]["aliases"])
    for entry in vocabulary["business_objects"]:
        name = entry["canonical_name"]
        ambiguous = set(entry["ambiguous_aliases"]) | generic_aliases
        for alias in {name.casefold(), *entry["aliases"]}:
            aliases[alias].append((name, alias in ambiguous, entry.get("context_required", False)))
    patterns = [
        (re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.IGNORECASE), aliases[alias])
        for alias in sorted(aliases, key=lambda phrase: (-len(phrase), phrase))
    ]
    requirement_modules, object_modules = srs_object_module_context(blocks, module_map, vocabulary)
    proposals = []
    for kind, fields in _SRS_FIELDS.items():
        for block in blocks[kind]:
            rid = block["id"]
            best: dict[str, SrsObjectLinkProposal] = {}
            for _, field in fields:
                seen_spans: list[tuple[int, int]] = []
                for pattern, owners in patterns:
                    for match in pattern.finditer(block.get(field, "")):
                        start, end = match.span()
                        if any(a <= start and end <= b and (a, b) != (start, end) for a, b in seen_spans):
                            continue
                        seen_spans.append((start, end))
                        for name, ambiguous, context_required in owners:
                            decision = policy.decide(
                                rid, name, ambiguous=ambiguous, context_required=context_required,
                                same_module=requirement_modules.get(rid) in object_modules[name],
                            )
                            pending = ambiguous or context_required
                            candidate = SrsObjectLinkProposal(
                                requirement_id=rid, object=name, quote=match.group(),
                                matched_by="ambiguous" if pending else "deterministic",
                                status="needs_review" if pending else "auto_accepted",
                                policy_decision=decision,
                            )
                            previous = best.get(name)
                            if previous is None or (
                                candidate.is_accepted, not pending, len(candidate.quote)
                            ) > (previous.is_accepted, previous.status == "auto_accepted", len(previous.quote)):
                                best[name] = candidate
            proposals.extend(best.values())
    return sorted(proposals, key=lambda p: (p.requirement_id, p.object))


def _build_srs_chunks(
    blocks: dict[str, list[dict[str, Any]]],
    registry: EntityRegistry,
    source_file: str,
    data_version: str,
    model_name: str,
    max_seq_len: int,
) -> tuple[list[EvidenceChunk], dict[int, str]]:
    tokenizer = _load_embedding_tokenizer(model_name)
    chunks: list[EvidenceChunk] = []

    def token_count(content: str) -> int:
        return len(tokenizer.encode(content, add_special_tokens=True, truncation=False, verbose=False))

    def add(block_id: str, content: str, order: int = 0) -> str:
        chunk = EvidenceChunk(
            source_id=srs_source_id(data_version, block_id),
            file_path=source_file,
            content=content,
            chunk_order_index=order,
            record_kind="srs_document",
            token_count=token_count(content),
        )
        chunks.append(chunk)
        return chunk.source_id

    def add_group(block_id: str, heading: str, sections: list[str]) -> dict[int, str]:
        source_by_section = {}
        pending: list[str] = []
        start = 1
        part = 0
        for section in sections:
            if pending and token_count("\n\n".join([heading, *pending, section])) > max_seq_len:
                sid = add(block_id if part == 0 else f"{block_id}:part-{part + 1}", "\n\n".join([heading, *pending]), part)
                source_by_section.update(dict.fromkeys(range(start, start + len(pending)), sid))
                start += len(pending)
                part += 1
                pending = []
            pending.append(section)
        if pending:
            sid = add(block_id if part == 0 else f"{block_id}:part-{part + 1}", "\n\n".join([heading, *pending]), part)
            source_by_section.update(dict.fromkeys(range(start, start + len(pending)), sid))
        return source_by_section

    shared_fields = {"main_flow": "Main flow", "exception_handling": "Exception handling"}
    variants = {
        field: list(dict.fromkeys(block[field] for block in blocks["fr"] if block.get(field)))
        for field in shared_fields
    }
    variant_sources = {
        field: add_group(
            f"shared-{field.replace('_', '-')}",
            f"SRS shared {label.lower()}",
            [f"Variant {i}\n{text}" for i, text in enumerate(variants[field], start=1)],
        )
        for field, label in shared_fields.items()
    }
    for kind, fields in _SRS_FIELDS.items():
        for block in blocks[kind]:
            rid = block["id"]
            entity = registry.get(canonical_requirement_name(rid))
            if entity is None:
                raise ValueError(f"SRS requirement {rid} is missing from the registry")
            lines = [f"{rid} | {kind.upper()}"]
            if module := entity.properties.get("module"):
                lines.append(f"Module: {module}")
            lines.extend(f"{label}: {block[key]}" for label, key in fields if block.get(key))
            for field, label in shared_fields.items():
                if block.get(field):
                    variant = variants[field].index(block[field]) + 1
                    lines.append(f"{label}: variant {variant} in {variant_sources[field][variant]}")
            add(rid, "\n".join(lines))

    for block in blocks["chapter"]:
        add(block["id"], f"{block['id']} {block['chapter_title']}\nPurpose and scope: {block['purpose_and_scope']}"
            f"\nPrincipal business records: {block['principal_business_records']}")
    for block in blocks["ac"]:
        add(block["id"], f"{block['id']} {block['acceptance_area']}\nPass condition: {block['pass_condition']}")
    for block in blocks["appendix_a"]:
        add(block["id"], f"Appendix A {block['id']} {block['scenario']}\n{block['steps_expected_outcome']}")
    for block in blocks["section_3_process"]:
        add(block["id"], f"Section {block['id']} {block['name']}\n{block['text']}")

    user_classes, = blocks["section_2_3"]
    add_group("2.3", "Section 2.3 User classes", [
        f"{row['user_class']}\nResponsibilities: {row['responsibilities']}\nAccess principle: {row['access_principle']}"
        for row in user_classes["rows"]
    ])
    trace, = blocks["traceability_30_1"]
    trace_sources = add_group("30.1", "Table 30.1 Traceability", [
        f"Row {i}: {row['requirement_family']}\nPrimary process: {row['primary_process']}"
        f"\nVerification evidence: {row['verification_evidence']}"
        for i, row in enumerate(trace["rows"], start=1)
    ])
    add_group("glossary", "SRS glossary", [f"{row['term']}\n{row['definition']}" for row in blocks["glossary"]])
    return chunks, trace_sources


def _srs_prose(value: str) -> str:
    return truncate_at_word_boundary(value, 450)


def _srs_sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def extract_srs_kg(
    blocks: dict[str, list[dict[str, Any]]],
    registry: EntityRegistry,
    process_map: dict[str, Any],
    proposals: list[SrsObjectLinkProposal],
    policy: SrsObjectLinkPolicy,
    *,
    data_version: str,
    source_file: str,
    model_name: str,
    max_seq_len: int,
) -> ExtractedKG:
    """Build offline descriptions, evidence and edges from the registry and deterministic matches."""
    chunks, trace_sources = _build_srs_chunks(blocks, registry, source_file, data_version, model_name, max_seq_len)
    relationships: list[KGRelationship] = []
    process_modules: dict[str, list[str]] = {}
    process_requirements: Counter[str] = Counter()
    object_requirements: dict[str, list[str]] = {}
    mappings_by_module: dict[str, list[dict[str, Any]]] = {}

    def link(
        src: str,
        src_type: EntityType,
        relationship: RelationshipType,
        tgt: str,
        tgt_type: EntityType,
        description: str,
        source_ids: list[str],
    ) -> None:
        relationships.append(KGRelationship(
            src_id=src,
            src_type=src_type,
            rel_type=relationship,
            tgt_id=tgt,
            tgt_type=tgt_type,
            description=description,
            keywords=[relationship.value, *_SRS_LINK_KEYWORDS[relationship]],
            source_ids=source_ids,
            file_paths=[source_file],
        ))

    def trace_basis(mapping: dict[str, Any]) -> str:
        row = mapping["table_30_1"]
        if mapping["basis"] == "interpreted":
            return f"interpretation of SRS table 30.1, which lists {row['requirement_family']} under {row['primary_process']}"
        return f"SRS table 30.1 assigns the {row['requirement_family']} requirement family to {row['primary_process']}"

    for mapping in process_map["module_process_mappings"]:
        module, process = mapping["module"], mapping["process"]
        row = mapping["table_30_1"]["row"]
        mappings_by_module.setdefault(module, []).append(mapping)
        process_modules.setdefault(process, []).append(module)
        link(canonical_module_name(module), EntityType.MODULE, RelationshipType.PARTICIPATES_IN,
             f"BusinessProcess {process}", EntityType.BUSINESS_PROCESS,
             f"Module {module} participates in {process}. Basis: {trace_basis(mapping)}.", [trace_sources[row]])

    for kind in _SRS_FIELDS:
        for block in blocks[kind]:
            name = canonical_requirement_name(block["id"])
            entity = registry.entities[name]
            module = entity.properties.get("module")
            if kind == "fr":
                intro = f"{name} is a functional requirement"
                if module:
                    intro += f" for the {module} module"
                if block.get("title"):
                    intro += f", titled {_srs_prose(block['title'])}"
                sentences = [_srs_sentence(intro)]
                for label, key in (("", "requirement"), ("Rationale: ", "rationale"), ("Acceptance evidence: ", "acceptance_evidence")):
                    if block.get(key):
                        sentences.append(_srs_sentence(label + _srs_prose(block[key])))
                entity.description = " ".join(sentences)
            else:
                label, title_key, text_key = (
                    ("a non-functional requirement", "quality_attribute", "requirement")
                    if kind == "nfr" else ("a business rule", "name", "mandatory_behavior")
                )
                title = f" ({_srs_prose(block[title_key])})" if block.get(title_key) else ""
                body = f": {_srs_prose(block[text_key])}" if block.get(text_key) else ""
                entity.description = _srs_sentence(f"{name} is {label}{title}{body}")
            if module:
                link(name, EntityType.REQUIREMENT, RelationshipType.BELONGS_TO,
                     canonical_module_name(module), EntityType.MODULE,
                     f"{name} belongs to the {module} module according to the SRS chapter that defines it.",
                     entity.source_ids.copy())
                for mapping in mappings_by_module.get(module, []):
                    process = mapping["process"]
                    process_requirements[process] += 1
                    row = mapping["table_30_1"]["row"]
                    link(name, EntityType.REQUIREMENT, RelationshipType.SUPPORTS,
                         f"BusinessProcess {process}", EntityType.BUSINESS_PROCESS,
                         f"{name} supports the {process} business process. Basis: {trace_basis(mapping)}.",
                         [*entity.source_ids, trace_sources[row]])

    for proposal in proposals:
        if not proposal.is_accepted:
            continue
        name = canonical_requirement_name(proposal.requirement_id)
        object_requirements.setdefault(proposal.object, []).append(proposal.requirement_id)
        link(name, EntityType.REQUIREMENT, RelationshipType.INVOLVES,
             f"BusinessObject {proposal.object}", EntityType.BUSINESS_OBJECT,
             f'{name} involves the {proposal.object} business object. The requirement states: "{proposal.quote}".',
             registry.entities[name].source_ids.copy())

    for entity in registry.by_type(EntityType.BUSINESS_PROCESS):
        name = entity.properties["name"]
        sentences = [f"{entity.entity_name} is an end-to-end business process in the SRS."]
        if entity.properties.get("text"):
            sentences.append(_srs_sentence(_srs_prose(entity.properties["text"])))
        sentences.append(f"It is supported by {process_requirements[name]} requirements.")
        if modules := process_modules.get(name):
            sentences.append(f"It involves modules {', '.join(sorted(set(modules)))}.")
        entity.description = " ".join(sentences)

    chapters = {chapter["id"]: chapter for chapter in blocks["chapter"]}
    for entity in registry.by_type(EntityType.BUSINESS_OBJECT):
        ids = sorted(set(object_requirements.get(entity.properties["name"], [])))
        chapter_labels = [
            f"chapter {chapters[cid]['chapter_number']} ({_srs_prose(chapters[cid]['chapter_title'])})"
            for cid in entity.properties["chapters"]
        ]
        sentences = [f"{entity.entity_name} is a business record type listed in SRS {', '.join(chapter_labels)}."]
        if definition := entity.properties.get("glossary_definition"):
            sentences.append(_srs_sentence(_srs_prose(definition)))
        if ids:
            requirement_label = "requirement" if len(ids) == 1 else "requirements"
            sentences.append(f"It appears in {len(ids)} {requirement_label}, for example {', '.join(ids[:3])}.")
        modules = sorted({
            module for rid in ids
            if (module := registry.entities[canonical_requirement_name(rid)].properties.get("module"))
        })
        if modules:
            sentences.append(f"It is involved in modules {', '.join(modules)}.")
        entity.description = " ".join(sentences)

    return ExtractedKG(
        entities=list(registry.entities.values()),
        relationships=relationships,
        chunks=chunks,
        chunks_over_token_limit=[
            (chunk.source_id, chunk.token_count)
            for chunk in chunks
            if chunk.token_count is not None and chunk.token_count > max_seq_len
        ],
        max_seq_len=max_seq_len,
        srs_object_link_policy_sha256=policy.sha256,
    )


def main() -> int:
    import argparse
    from collections import Counter
    from statistics import median
    from src.ingestion.csv_parser import parse_csv_sources

    parser = argparse.ArgumentParser(description="PRISM Structured Extractor")
    parser.add_argument("--ocr", action="store_true", help="Test OCR chunk building and BGE-M3 token counts.")
    args = parser.parse_args()

    if args.ocr:
        from src.ingestion.ocr_parser import parse_ocr_records
        from src.knowledge_graph.validator import validate_ocr_records

        csv_data = parse_csv_sources()
        ocr_data = parse_ocr_records()
        ocr_val = validate_ocr_records(ocr_data, csv_data)
        chunks, over_limit, max_seq_len = extract_ocr_chunks(
            ocr_data, ocr_val.ocr_checks, count_tokens=True
        )
        toks = [c.token_count or 0 for c in chunks]
        print("=== OCR Chunk Extractor Test Run ===")
        print(
            f"OCR chunks built: {len(chunks)}, tokens min={min(toks)}, "
            f"median={median(toks):.1f}, max={max(toks)}, over_{max_seq_len}={len(over_limit)}"
        )
        if over_limit:
            print("Sample chunks over limit:", over_limit[:5])
        print("Sample OCR chunk:\n" + chunks[0].content)
        return 0

    from src.ingestion.log_parser import parse_failure_logs
    from src.knowledge_graph.entity_registry import build_entity_registry, select_pilot_slice

    csv_data = parse_csv_sources()
    log_data = parse_failure_logs()
    pilot_csv, pilot_logs, _ = select_pilot_slice(csv_data, log_data)
    registry = build_entity_registry(pilot_csv, pilot_logs)

    # Standalone test: pass log_checks=None (validator.py supplies authoritative MATCHED/CONFLICT in File #7)
    kg = extract_structured_kg(pilot_csv, pilot_logs, registry, log_checks=None, count_tokens=True)

    rel_counts = dict(sorted(Counter(r.rel_type.value for r in kg.relationships).items()))
    tc_lens = [len(e.description) for e in kg.entities if e.entity_type == EntityType.TEST_CASE]
    other_lens = [len(e.description) for e in kg.entities if e.entity_type != EntityType.TEST_CASE]
    chunk_toks = [c.token_count or 0 for c in kg.chunks]

    print("=== Structured Extractor Test Run (Pilot Slice, pre-validator) ===")
    print(f"Entities: {len(kg.entities)}, Relationships: {len(kg.relationships)}, Chunks: {len(kg.chunks)}")
    print(f"Relationships by type: {rel_counts}")
    print(
        f"TestCase description chars: min={min(tc_lens)}, median={median(tc_lens):.1f}, max={max(tc_lens)}"
    )
    print(
        f"Non-TestCase description chars: min={min(other_lens)}, median={median(other_lens):.1f}, max={max(other_lens)}"
    )
    print(
        f"Chunk BGE-M3 tokens: min={min(chunk_toks)}, median={median(chunk_toks):.1f}, "
        f"max={max(chunk_toks)}, over_{kg.max_seq_len}={len(kg.chunks_over_token_limit)}"
    )
    for et in (EntityType.TEST_CASE, EntityType.DEFECT, EntityType.MODULE, EntityType.ERROR_SIGNATURE):
        sample = next(e for e in kg.entities if e.entity_type == et)
        print(f"Sample {et.value}: {sample.description}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
