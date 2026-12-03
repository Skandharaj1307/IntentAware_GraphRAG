"""Read-only baseline snapshot, workspace backup, and baseline context capture (Step 0 / Step 9)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from neo4j import GraphDatabase

from src.rag.indexer import IndexerConfig, _get_bge_tokenizer, build_embedding_func, build_llm_model_func


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Core existing processed files that must remain untouched by OCR extension
CORE_PROCESSED_FILES = (
    "entities.jsonl",
    "relationships.jsonl",
    "chunks.jsonl",
    "validation_report.csv",
    "ingestion_manifest.json",
)

# Deterministic benchmark probes (no LLM required; uses explicit keywords + only_need_context=True)
DEFAULT_BENCHMARK_PROBES: list[dict[str, Any]] = [
    {
        "id": "bench_defect_001",
        "query": "Defect BUG-000001 details, execution, build, and root cause",
        "hl_keywords": ["Defect", "Build", "TestExecution"],
        "ll_keywords": ["Defect BUG-000001"],
    },
    {
        "id": "bench_testcase_001",
        "query": "TestCase TC-000001 module, feature, requirement, and acceptance criteria",
        "hl_keywords": ["TestCase", "Module", "Feature", "Requirement"],
        "ll_keywords": ["TestCase TC-000001"],
    },
    {
        "id": "bench_module_accounting",
        "query": "Module Accounting summary of features, test cases, executions, defects, and logs",
        "hl_keywords": ["Module"],
        "ll_keywords": ["Module Accounting"],
    },
    {
        "id": "bench_build_5521",
        "query": "Build B-5521 executions and defects found or fixed",
        "hl_keywords": ["Build"],
        "ll_keywords": ["Build B-5521"],
    },
    {
        "id": "bench_errsig_hr",
        "query": "ErrorSignature AccessError in HR failure logs and conflicts",
        "hl_keywords": ["ErrorSignature"],
        "ll_keywords": ["ErrorSignature AccessError in HR"],
    },
]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_processed(processed_dir: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for path in sorted(processed_dir.iterdir()):
        if not path.is_file():
            continue
        stat = path.stat()
        files[path.name] = {
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": _file_sha256(path),
            "is_core": path.name in CORE_PROCESSED_FILES,
        }
    return files


def _snapshot_workspace_storage(workspace_dir: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    if not workspace_dir.exists():
        return files
    for path in sorted(workspace_dir.iterdir()):
        if not path.is_file():
            continue
        stat = path.stat()
        files[path.name] = {
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "mtime_iso": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        }
    return files


def _snapshot_neo4j(cfg: IndexerConfig) -> dict[str, Any]:
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password), connection_timeout=10.0)
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            node_count = session.run(f"MATCH (n:`{cfg.workspace}`) RETURN count(n) AS c").single()["c"]
            rel_count = session.run(
                f"MATCH (n:`{cfg.workspace}`)-[r]->(m:`{cfg.workspace}`) RETURN count(r) AS c"
            ).single()["c"]
            type_rows = session.run(
                f"MATCH (n:`{cfg.workspace}`) RETURN n.entity_type AS t, count(n) AS c ORDER BY t"
            )
            counts_by_type = {row["t"]: row["c"] for row in type_rows}

            # Hash every (entity_id, description) sorted deterministically to verify byte-identical descriptions
            desc_hash = hashlib.sha256()
            desc_rows = session.run(
                f"MATCH (n:`{cfg.workspace}`) RETURN n.entity_id AS eid, coalesce(n.description, '') AS d ORDER BY eid"
            )
            desc_count = 0
            for row in desc_rows:
                desc_count += 1
                desc_hash.update(f"{row['eid']}\t{row['d']}\n".encode("utf-8"))

            return {
                "workspace_label": cfg.workspace,
                "nodes": node_count,
                "relationships": rel_count,
                "counts_by_type": counts_by_type,
                "entity_descriptions_hashed": desc_count,
                "descriptions_sha256": desc_hash.hexdigest(),
            }
    finally:
        driver.close()


def backup_workspace_storage(cfg: IndexerConfig) -> Path:
    """Copy main workspace storage files into a timestamped backup folder."""
    ws_dir = cfg.working_dir / cfg.workspace
    if not ws_dir.exists():
        raise FileNotFoundError(f"Main workspace storage directory not found: {ws_dir}")

    total_bytes = sum(p.stat().st_size for p in ws_dir.iterdir() if p.is_file())
    free_bytes = shutil.disk_usage(PROJECT_ROOT).free
    if free_bytes < total_bytes + 512 * 1024 * 1024:
        raise RuntimeError(
            f"Insufficient disk space for backup: need {total_bytes / 1e9:.2f} GB, free {free_bytes / 1e9:.2f} GB"
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = PROJECT_ROOT / "backups" / f"{cfg.workspace}_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    copied = 0
    for src in sorted(ws_dir.iterdir()):
        if not src.is_file() or src.name.endswith(".lock"):
            continue
        shutil.copy2(src, backup_dir / src.name)
        copied += 1

    print(f"[Backup] Copied {copied} files ({total_bytes / (1024 * 1024):.2f} MB) -> {backup_dir}")
    return backup_dir


async def capture_baseline_contexts(
    cfg: IndexerConfig,
    output_path: Path,
    probes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Capture context-only LightRAG mix results (no LLM calls) for regression comparison."""
    probe_list = probes or DEFAULT_BENCHMARK_PROBES
    os.environ["NEO4J_URI"] = cfg.neo4j_uri
    os.environ["NEO4J_USERNAME"] = cfg.neo4j_username
    os.environ["NEO4J_PASSWORD"] = cfg.neo4j_password
    os.environ["NEO4J_DATABASE"] = cfg.neo4j_database

    rag = LightRAG(
        working_dir=str(cfg.working_dir),
        workspace=cfg.workspace,
        kv_storage="JsonKVStorage",
        vector_storage="NanoVectorDBStorage",
        graph_storage="Neo4JStorage",
        doc_status_storage="JsonDocStatusStorage",
        tokenizer=_get_bge_tokenizer(cfg),
        embedding_func=build_embedding_func(cfg),
        embedding_batch_num=cfg.embedding_batch_size,
        embedding_func_max_async=1,
        llm_model_func=build_llm_model_func(cfg),
        llm_model_name=cfg.ollama_model,
        top_k=cfg.top_k,
        chunk_top_k=cfg.chunk_top_k,
        cosine_better_than_threshold=cfg.cosine_better_than_threshold,
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": cfg.cosine_better_than_threshold},
        enable_llm_cache=False,
        auto_manage_storages_states=False,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=cfg.workspace)

    results: list[dict[str, Any]] = []
    try:
        for p in probe_list:
            param = QueryParam(
                mode="mix",
                only_need_context=True,
                top_k=cfg.top_k,
                chunk_top_k=cfg.chunk_top_k,
                hl_keywords=p["hl_keywords"],
                ll_keywords=p["ll_keywords"],
                enable_rerank=False,
            )
            ctx = str(await rag.aquery(p["query"], param=param))
            results.append(
                {
                    "id": p["id"],
                    "query": p["query"],
                    "hl_keywords": p["hl_keywords"],
                    "ll_keywords": p["ll_keywords"],
                    "context_chars": len(ctx),
                    "context_sha256": hashlib.sha256(ctx.encode("utf-8")).hexdigest(),
                    "context": ctx,
                }
            )
    finally:
        await rag.finalize_storages()

    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "workspace": cfg.workspace,
        "probes": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Contexts] Saved {len(results)} baseline contexts -> {output_path}")
    return payload


def build_snapshot(cfg: IndexerConfig) -> dict[str, Any]:
    ws_dir = cfg.working_dir / cfg.workspace
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "workspace": cfg.workspace,
        "processed_files": _snapshot_processed(cfg.processed_dir),
        "workspace_storage_files": _snapshot_workspace_storage(ws_dir),
        "neo4j": _snapshot_neo4j(cfg),
    }


def compare_snapshots(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare current snapshot against baseline for Step 9 regression proof."""
    core_diffs: dict[str, str] = {}
    for fname in CORE_PROCESSED_FILES:
        b_meta = baseline["processed_files"].get(fname)
        c_meta = current["processed_files"].get(fname)
        if b_meta is None or c_meta is None:
            core_diffs[fname] = f"missing (baseline={b_meta is not None}, current={c_meta is not None})"
        elif b_meta["sha256"] != c_meta["sha256"]:
            core_diffs[fname] = f"sha256 changed: {b_meta['sha256'][:12]} -> {c_meta['sha256'][:12]}"

    new_processed = sorted(
        set(current["processed_files"].keys()) - set(baseline["processed_files"].keys())
    )

    storage_changes: dict[str, Any] = {}
    all_sfiles = sorted(
        set(baseline["workspace_storage_files"].keys()) | set(current["workspace_storage_files"].keys())
    )
    for fname in all_sfiles:
        b = baseline["workspace_storage_files"].get(fname)
        c = current["workspace_storage_files"].get(fname)
        if b != c:
            storage_changes[fname] = {"before": b, "after": c}

    b_neo = baseline["neo4j"]
    c_neo = current["neo4j"]
    return {
        "core_processed_diffs": core_diffs,
        "new_processed_files": new_processed,
        "workspace_storage_changes": storage_changes,
        "neo4j_before": b_neo,
        "neo4j_after": c_neo,
        "descriptions_byte_identical": b_neo["descriptions_sha256"] == c_neo["descriptions_sha256"],
    }


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Read-only state snapshot & backup for PRISM.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Snapshot JSON output path (default: processed/baseline_snapshot.json).",
    )
    parser.add_argument("--backup", action="store_true", help="Copy main workspace storage files to backups/.")
    parser.add_argument(
        "--save-contexts",
        action="store_true",
        help="Save context-only mix query baselines to processed/baseline_contexts.json.",
    )
    parser.add_argument(
        "--contexts-output",
        type=Path,
        default=None,
        help="Context JSON output path (default: processed/baseline_contexts.json).",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Compare newly captured snapshot against a baseline JSON.",
    )
    args = parser.parse_args()

    cfg = IndexerConfig.from_env()
    out_path = args.output or (cfg.processed_dir / "baseline_snapshot.json")
    ctx_path = args.contexts_output or (cfg.processed_dir / "baseline_contexts.json")

    if args.save_contexts:
        asyncio.run(capture_baseline_contexts(cfg, ctx_path))

    if args.backup:
        backup_workspace_storage(cfg)

    snapshot = build_snapshot(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"[Snapshot] Saved -> {out_path}")
    print(
        f"[Snapshot] Neo4j ({snapshot['neo4j']['workspace_label']}): "
        f"nodes={snapshot['neo4j']['nodes']}, rels={snapshot['neo4j']['relationships']}, "
        f"descriptions_sha256={snapshot['neo4j']['descriptions_sha256'][:16]}..."
    )

    if args.verify_against:
        baseline = json.loads(args.verify_against.read_text(encoding="utf-8"))
        diff = compare_snapshots(baseline, snapshot)
        print("[Regression Diff]", json.dumps(diff, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
