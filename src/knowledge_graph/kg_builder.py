"""Assemble LightRAG custom_kg structures, consolidate edges, and write processed/*.jsonl."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import yaml
from dotenv import load_dotenv

from src.ingestion.csv_parser import parse_csv_sources
from src.ingestion.log_parser import parse_failure_logs
from src.knowledge_graph.entity_registry import (
    PilotSelectionStats,
    build_entity_registry,
    build_srs_entity_registry,
    select_pilot_slice,
)
from src.knowledge_graph.ontology import EntityType, EvidenceChunk, KGEntity, KGRelationship
from src.knowledge_graph.structured_extractor import (
    ExtractedKG,
    SrsObjectLinkPolicy,
    extract_srs_kg,
    extract_structured_kg,
    propose_srs_object_links,
)
from src.knowledge_graph.validator import (
    KGValidationResult,
    SourceValidationResult,
    print_validation_summary,
    validate_extracted_kg,
    validate_sources,
    validate_srs_kg,
    write_validation_report,
)


if TYPE_CHECKING:
    from src.ingestion.srs_parser import SrsParserSettings


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(slots=True)
class ConsolidatedRelationship:
    """Undirected-pair consolidated relationship matching LightRAG's graph/VDB contract."""

    src_id: str
    tgt_id: str
    description: str
    keywords: str
    weight: float
    source_id: str
    source_ids: list[str]
    file_path: str
    file_paths: list[str]
    logical_relations: list[dict[str, str]]


@dataclass(slots=True)
class KGBuildArtifacts:
    """Paths and summary metrics produced by build_and_save_kg."""

    processed_dir: Path
    entities_path: Path
    relationships_path: Path
    chunks_path: Path
    validation_report_path: Path
    pilot_stats: PilotSelectionStats | None
    entity_count: int
    logical_relationship_count: int
    consolidated_relationship_count: int
    chunk_count: int
    source_validation: SourceValidationResult
    kg_validation: KGValidationResult


def _resolve_processed_dir(processed_dir: Path | None = None) -> Path:
    if processed_dir is not None:
        return processed_dir.resolve()
    load_dotenv(PROJECT_ROOT / ".env")
    raw = Path(os.getenv("PROCESSED_DIR", "./processed"))
    return raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


def consolidate_relationships_for_lightrag(
    relationships: list[KGRelationship],
) -> list[ConsolidatedRelationship]:
    """Consolidate logical directed edges sharing an undirected (src, tgt) endpoint pair."""
    grouped: dict[tuple[str, str], list[KGRelationship]] = {}
    for rel in relationships:
        pair = (rel.src_id, rel.tgt_id) if rel.src_id <= rel.tgt_id else (rel.tgt_id, rel.src_id)
        grouped.setdefault(pair, []).append(rel)

    consolidated: list[ConsolidatedRelationship] = []
    for pair, rels in grouped.items():
        # Preserve deterministic ordering
        rels_sorted = sorted(rels, key=lambda r: (r.rel_type.value, r.src_id, r.tgt_id))
        descriptions = []
        seen_desc: set[str] = set()
        keywords: list[str] = []
        seen_kw: set[str] = set()
        source_ids: list[str] = []
        seen_sids: set[str] = set()
        file_paths: list[str] = []
        seen_fps: set[str] = set()
        logical_meta: list[dict[str, str]] = []

        for r in rels_sorted:
            if r.description not in seen_desc:
                descriptions.append(r.description)
                seen_desc.add(r.description)
            for kw in r.keywords:
                if kw not in seen_kw:
                    keywords.append(kw)
                    seen_kw.add(kw)
            for sid in r.source_ids:
                if sid not in seen_sids:
                    source_ids.append(sid)
                    seen_sids.add(sid)
            for fp in r.file_paths:
                if fp not in seen_fps:
                    file_paths.append(fp)
                    seen_fps.add(fp)
            logical_meta.append(
                {
                    "src_id": r.src_id,
                    "src_type": r.src_type.value,
                    "rel_type": r.rel_type.value,
                    "tgt_id": r.tgt_id,
                    "tgt_type": r.tgt_type.value,
                }
            )

        first = rels_sorted[0]
        consolidated.append(
            ConsolidatedRelationship(
                src_id=first.src_id,
                tgt_id=first.tgt_id,
                description=" ".join(descriptions),
                keywords=", ".join(keywords),
                weight=max(1.0, float(len(source_ids))),
                source_id=source_ids[0],
                source_ids=source_ids,
                file_path=file_paths[0] if file_paths else "custom_kg",
                file_paths=file_paths,
                logical_relations=logical_meta,
            )
        )
    return consolidated


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Processed JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _processed_kg_rows(
    kg: ExtractedKG,
) -> tuple[dict[str, list[dict[str, Any]]], list[ConsolidatedRelationship]]:
    entity_rows = [
        {
            "entity_name": e.entity_name,
            "entity_type": e.entity_type.value,
            "description": e.description,
            "source_id": e.source_ids[0],
            "source_ids": e.source_ids,
            "file_path": e.file_paths[0] if e.file_paths else "custom_kg",
            "file_paths": e.file_paths,
            "properties": e.properties,
        }
        for e in sorted(kg.entities, key=lambda x: (x.entity_type.value, x.entity_name))
    ]

    consolidated_rels = consolidate_relationships_for_lightrag(kg.relationships)
    rel_rows = [
        {
            "src_id": r.src_id,
            "tgt_id": r.tgt_id,
            "description": r.description,
            "keywords": r.keywords,
            "weight": r.weight,
            "source_id": r.source_id,
            "source_ids": r.source_ids,
            "file_path": r.file_path,
            "file_paths": r.file_paths,
            "logical_relations": r.logical_relations,
        }
        for r in consolidated_rels
    ]

    chunk_rows = [
        {
            "source_id": c.source_id,
            "file_path": c.file_path,
            "content": c.content,
            "chunk_order_index": c.chunk_order_index,
            "record_kind": c.record_kind,
            "token_count": c.token_count,
        }
        for c in kg.chunks
    ]
    return {"entities": entity_rows, "relationships": rel_rows, "chunks": chunk_rows}, consolidated_rels


def persist_processed_kg(
    kg: ExtractedKG,
    processed_dir: Path | None = None,
) -> tuple[Path, Path, Path, list[ConsolidatedRelationship]]:
    """Persist entities.jsonl (source of truth), relationships.jsonl, and chunks.jsonl."""
    out_dir = _resolve_processed_dir(processed_dir)
    rows, consolidated_rels = _processed_kg_rows(kg)
    entities_path = out_dir / "entities.jsonl"
    relationships_path = out_dir / "relationships.jsonl"
    chunks_path = out_dir / "chunks.jsonl"

    _write_jsonl(entities_path, rows["entities"])
    _write_jsonl(relationships_path, rows["relationships"])
    _write_jsonl(chunks_path, rows["chunks"])
    return entities_path, relationships_path, chunks_path, consolidated_rels


def load_processed_kg(processed_dir: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Load persisted entities.jsonl, relationships.jsonl, and chunks.jsonl."""
    in_dir = _resolve_processed_dir(processed_dir)
    return {
        "entities": _read_jsonl(in_dir / "entities.jsonl"),
        "relationships": _read_jsonl(in_dir / "relationships.jsonl"),
        "chunks": _read_jsonl(in_dir / "chunks.jsonl"),
    }


def to_lightrag_custom_kg(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Strip internal metadata and return LightRAG's exact custom_kg payload."""
    return {
        "chunks": [
            {
                "content": c["content"],
                "source_id": c["source_id"],
                "file_path": c.get("file_path", "custom_kg"),
                "chunk_order_index": c.get("chunk_order_index", 0),
            }
            for c in chunks
        ],
        "entities": [
            {
                "entity_name": e["entity_name"],
                "entity_type": e["entity_type"],
                "description": e["description"],
                "source_id": e["source_id"],
                "file_path": e.get("file_path", "custom_kg"),
            }
            for e in entities
        ],
        "relationships": [
            {
                "src_id": r["src_id"],
                "tgt_id": r["tgt_id"],
                "description": r["description"],
                "keywords": r["keywords"],
                "weight": float(r.get("weight", 1.0)),
                "source_id": r["source_id"],
                "file_path": r.get("file_path", "custom_kg"),
            }
            for r in relationships
        ],
    }


def build_and_save_kg(
    *,
    pilot: bool = True,
    processed_dir: Path | None = None,
    count_tokens: bool = True,
) -> KGBuildArtifacts:
    """Run the full parse -> registry -> validate -> extract -> persist pipeline."""
    csv_data = parse_csv_sources()
    log_data = parse_failure_logs()

    pilot_stats: PilotSelectionStats | None = None
    if pilot:
        csv_data, log_data, pilot_stats = select_pilot_slice(csv_data, log_data)

    registry = build_entity_registry(csv_data, log_data)
    source_val = validate_sources(csv_data, log_data, registry)
    kg = extract_structured_kg(
        csv_data,
        log_data,
        registry,
        log_checks=source_val.log_checks,
        count_tokens=count_tokens,
    )
    kg_val = validate_extracted_kg(kg, csv_data, log_data, registry, source_val)

    out_dir = _resolve_processed_dir(processed_dir)
    report_path = write_validation_report(kg_val.all_issues, out_dir / "validation_report.csv")
    entities_path, relationships_path, chunks_path, consolidated_rels = persist_processed_kg(
        kg, out_dir
    )

    if kg_val.has_fatal_kg_errors:
        raise ValueError(
            f"KG validation failed with {len(kg_val.kg_issues)} issue(s); "
            f"first={kg_val.kg_issues[0]}"
        )

    return KGBuildArtifacts(
        processed_dir=out_dir,
        entities_path=entities_path,
        relationships_path=relationships_path,
        chunks_path=chunks_path,
        validation_report_path=report_path,
        pilot_stats=pilot_stats,
        entity_count=len(kg.entities),
        logical_relationship_count=len(kg.relationships),
        consolidated_relationship_count=len(consolidated_rels),
        chunk_count=len(kg.chunks),
        source_validation=source_val,
        kg_validation=kg_val,
    )


@dataclass(slots=True)
class OcrKGBuildArtifacts:
    """Paths and summary metrics for chunks-only OCR workspace build (Option B)."""

    processed_dir: Path
    ocr_chunks_path: Path
    ocr_validation_report_path: Path
    pilot: bool
    seed_defect_count: int | None
    chunk_count: int
    chunks_over_token_limit: list[tuple[str, int]]
    max_seq_len: int
    ocr_validation: Any


def load_processed_ocr_chunks(processed_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load persisted processed/ocr_chunks.jsonl."""
    in_dir = _resolve_processed_dir(processed_dir)
    return _read_jsonl(in_dir / "ocr_chunks.jsonl")


def to_lightrag_ocr_custom_kg(chunks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Convert OCR chunk dicts into LightRAG chunks-only custom_kg payload (Option B)."""
    return {
        "chunks": [
            {
                "content": c["content"],
                "source_id": c["source_id"],
                "file_path": c.get("file_path", "ocr"),
                "chunk_order_index": c.get("chunk_order_index", 0),
            }
            for c in chunks
        ],
        "entities": [],
        "relationships": [],
    }


def build_ocr_custom_kg(
    *,
    pilot: bool = True,
    processed_dir: Path | None = None,
    count_tokens: bool = True,
) -> OcrKGBuildArtifacts:
    """Build and persist processed/ocr_chunks.jsonl and processed/ocr_validation_report.csv (Option B)."""
    from src.ingestion.log_parser import ParsedLogDataset
    from src.ingestion.ocr_parser import ParsedOcrDataset, parse_ocr_records
    from src.knowledge_graph.structured_extractor import extract_ocr_chunks
    from src.knowledge_graph.validator import validate_ocr_records, write_ocr_validation_report

    csv_data = parse_csv_sources()
    ocr_data = parse_ocr_records()

    seed_defect_count: int | None = None
    if pilot:
        pilot_csv, _, pilot_stats = select_pilot_slice(
            csv_data,
            ParsedLogDataset(records=[], skipped_empty_blocks=0, files_processed=[]),
        )
        pilot_defect_ids = {r.record_id for r in pilot_csv.defects}
        seed_defect_count = pilot_stats.seed_defect_count
        selected_records = [r for r in ocr_data.records if r.bug_id in pilot_defect_ids]
        selected_ocr = ParsedOcrDataset(
            records=selected_records,
            files_processed=sorted({r.source_file for r in selected_records}),
            data_version=ocr_data.data_version,
        )
    else:
        selected_ocr = ocr_data

    ocr_val = validate_ocr_records(selected_ocr, csv_data)
    chunks, over_limit, max_seq_len = extract_ocr_chunks(
        selected_ocr,
        ocr_val.ocr_checks,
        count_tokens=count_tokens,
    )

    out_dir = _resolve_processed_dir(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_chunks_path = out_dir / "ocr_chunks.jsonl"
    ocr_report_path = write_ocr_validation_report(
        ocr_val.issues,
        out_dir / "ocr_validation_report.csv",
    )

    chunk_rows = [
        {
            "source_id": c.source_id,
            "file_path": c.file_path,
            "content": c.content,
            "chunk_order_index": c.chunk_order_index,
            "record_kind": c.record_kind,
            "token_count": c.token_count,
            "data_version": selected_ocr.data_version,
        }
        for c in chunks
    ]
    _write_jsonl(ocr_chunks_path, chunk_rows)

    return OcrKGBuildArtifacts(
        processed_dir=out_dir,
        ocr_chunks_path=ocr_chunks_path,
        ocr_validation_report_path=ocr_report_path,
        pilot=pilot,
        seed_defect_count=seed_defect_count,
        chunk_count=len(chunks),
        chunks_over_token_limit=over_limit,
        max_seq_len=max_seq_len,
        ocr_validation=ocr_val,
    )


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_and_save_srs_kg(
    settings: SrsParserSettings | None = None,
) -> dict[str, Any]:
    """Validate and export the approved deterministic SRS graph without opening a workspace."""
    from src.ingestion.srs_parser import SrsParserSettings, load_srs_blocks, validate_parsed_srs

    settings = settings or SrsParserSettings.from_env()
    out_dir = settings.processed_dir
    manifest_path = out_dir / "srs_ingestion_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") != "not_inserted":
        raise ValueError("The SRS manifest records ingestion activity. Offline export would overwrite that state.")

    blocks_path = out_dir / "srs_blocks.jsonl"
    pdf_hash = _sha256_file(settings.srs_path)
    blocks_hash = _sha256_file(blocks_path)
    parse_report = json.loads((out_dir / "srs_validation_report.json").read_text(encoding="utf-8"))
    if not parse_report["validation_passed"] or parse_report["source_pdf_sha256"] != pdf_hash:
        raise ValueError("The SRS validation report does not cover the configured source PDF")
    blocks = load_srs_blocks(blocks_path)
    validate_parsed_srs(blocks)

    config_dir = PROJECT_ROOT / "config"
    configs, config_hashes = {}, {}
    filenames = {
        "module_map": "srs_module_map.yaml",
        "process_map": "srs_process_map.yaml",
        "business_objects": "srs_business_objects.yaml",
    }
    for key, filename in filenames.items():
        contents = (config_dir / filename).read_bytes()
        configs[key] = yaml.safe_load(contents)
        config_hashes[filename] = hashlib.sha256(contents).hexdigest()
    policy_path = config_dir / "srs_object_link_policy.yaml"
    policy = SrsObjectLinkPolicy.load(policy_path)
    config_hashes[policy_path.name] = policy.sha256

    module_map, process_map, vocabulary = (configs[key] for key in filenames)
    proposals = propose_srs_object_links(blocks, vocabulary, module_map, policy)
    with (out_dir / "entities.jsonl").open(encoding="utf-8") as handle:
        existing_entities = [
            entity for line in handle if line.strip()
            if (entity := json.loads(line))["entity_type"] in {EntityType.MODULE, EntityType.REQUIREMENT}
        ]
    csv_ids = {
        rid for row in parse_csv_sources().testcases
        if (rid := row.fields.get("requirement_id"))
    }
    source_file = settings.srs_path.as_posix()
    if settings.srs_path.is_relative_to(PROJECT_ROOT):
        source_file = settings.srs_path.relative_to(PROJECT_ROOT).as_posix()
    registry = build_srs_entity_registry(
        blocks, module_map, process_map, vocabulary,
        existing_entities=existing_entities,
        csv_requirement_ids=csv_ids,
        linked_object_names={proposal.object for proposal in proposals if proposal.is_accepted},
        data_version=settings.srs_data_version,
        source_file=source_file,
    )
    model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    token_limit = int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512"))
    kg = extract_srs_kg(
        blocks, registry, process_map, proposals, policy,
        data_version=settings.srs_data_version,
        source_file=source_file,
        model_name=model,
        max_seq_len=token_limit,
    )
    validation = validate_srs_kg(
        kg, blocks, module_map, process_map, vocabulary, proposals, policy,
        existing_module_names={e["entity_name"] for e in existing_entities if e["entity_type"] == EntityType.MODULE},
        data_version=settings.srs_data_version,
        model_name=model,
        max_seq_len=token_limit,
    )
    validation.raise_for_errors()
    rows, _ = _processed_kg_rows(kg)
    artifact_names = {key: f"srs_{key}.jsonl" for key in rows}
    tokens = [row["token_count"] for row in rows["chunks"]]
    dataset = {
        "source_pdf_sha256": pdf_hash,
        "parsed_blocks_sha256": blocks_hash,
        "config_sha256": config_hashes,
    }
    configuration = {
        "data_version": settings.srs_data_version,
        "chunk_format_version": "v1",
        "embedding_model": model,
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", "1024")),
        "embedding_max_seq_len": token_limit,
    }
    manifest = {
        "status": "not_inserted",
        "source_pdf": source_file,
        **dataset,
        "dataset_fingerprint": hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest(),
        "configuration": configuration,
        "config_fingerprint": hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest(),
        "batches": {},
        "counts": {key: len(value) for key, value in rows.items()},
        "logical_relationship_count": len(kg.relationships),
        "validation": asdict(validation),
        "chunk_tokens": {"min": min(tokens), "median": median(tokens), "max": max(tokens)},
    }
    with TemporaryDirectory(prefix=".srs-export-", dir=out_dir) as directory:
        staged_dir = Path(directory)
        for key, filename in artifact_names.items():
            _write_jsonl(staged_dir / filename, rows[key])
        manifest["artifact_sha256"] = {
            filename: _sha256_file(staged_dir / filename) for filename in artifact_names.values()
        }
        staged_manifest = staged_dir / manifest_path.name
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in artifact_names.values():
            (staged_dir / filename).replace(out_dir / filename)
        staged_manifest.replace(manifest_path)

    return manifest


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="PRISM KG Builder")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ocr", action="store_true", help="Build OCR chunks-only JSONL without touching main KG files.")
    mode.add_argument("--srs", action="store_true", help="Validate and export the offline SRS knowledge graph.")
    parser.add_argument("--full", action="store_true", help="Build all records instead of the 500-defect pilot slice (with --ocr).")
    args = parser.parse_args()

    if args.srs:
        manifest = build_and_save_srs_kg()
        print("=== Offline SRS export validated ===")
        print("Entity counts:", manifest["validation"]["expected_entity_counts"])
        print("Relationship counts:", manifest["validation"]["expected_relationship_counts"])
        print("Chunk tokens:", manifest["chunk_tokens"])
        print("Output directory:", _resolve_processed_dir())
        print("Manifest status:", manifest["status"])
        return 0

    if args.ocr:
        from statistics import median
        from src.knowledge_graph.validator import print_ocr_validation_summary

        art = build_ocr_custom_kg(pilot=not args.full, count_tokens=True)
        loaded = load_processed_ocr_chunks(art.processed_dir)
        payload = to_lightrag_ocr_custom_kg(loaded[:5])
        toks = [c.get("token_count") or 0 for c in loaded]
        print(f"=== OCR KG Builder Test Run ({'Full' if args.full else 'Pilot'} Slice) ===")
        if art.seed_defect_count is not None:
            print(f"Pilot seed defects: {art.seed_defect_count}")
        print(f"OCR chunks persisted: {art.chunk_count} -> {art.ocr_chunks_path}")
        print(f"OCR validation report: {art.ocr_validation_report_path}")
        print_ocr_validation_summary(art.ocr_validation)
        print(
            f"Token stats: min={min(toks)}, median={median(toks):.1f}, max={max(toks)}, "
            f"over_{art.max_seq_len}={len(art.chunks_over_token_limit)}"
        )
        print("LightRAG custom_kg payload keys:", {k: len(v) for k, v in payload.items()})
        return 0

    artifacts = build_and_save_kg(pilot=True, count_tokens=True)
    loaded = load_processed_kg(artifacts.processed_dir)
    custom_kg = to_lightrag_custom_kg(
        loaded["entities"][:5],
        loaded["relationships"][:5],
        loaded["chunks"][:5],
    )

    print("=== KG Builder Test Run (Pilot Slice) ===")
    if artifacts.pilot_stats is not None:
        print(f"Pilot selection: {artifacts.pilot_stats}")
    print(f"Entities persisted: {artifacts.entity_count} -> {artifacts.entities_path}")
    print(
        f"Relationships: logical={artifacts.logical_relationship_count}, "
        f"consolidated={artifacts.consolidated_relationship_count} -> {artifacts.relationships_path}"
    )
    print(f"Chunks persisted: {artifacts.chunk_count} -> {artifacts.chunks_path}")
    print(f"Validation report: {artifacts.validation_report_path}")
    print_validation_summary(artifacts.source_validation, artifacts.kg_validation)
    print(
        "LightRAG custom_kg payload keys:",
        {k: len(v) for k, v in custom_kg.items()},
    )
    print("Sample custom_kg entity:", custom_kg["entities"][0])
    print("Sample custom_kg relationship:", custom_kg["relationships"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
