"""Gate probe (Section 7): verify LightRAG ainsert_custom_kg, re-insertion, deletion, and multi-workspace isolation."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import Any

from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import EmbeddingFunc, compute_mdhash_id
from neo4j import GraphDatabase

from src.rag.indexer import (
    IndexerConfig,
    _encode_sync,
    _get_bge_tokenizer,
    build_llm_model_func,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _cleanup_scratch(cfg: IndexerConfig, scratch_ws: str) -> None:
    ws_dir = cfg.working_dir / scratch_ws
    if ws_dir.exists():
        shutil.rmtree(ws_dir)

    driver = GraphDatabase.driver(
        cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password), connection_timeout=10.0
    )
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            session.run(f"MATCH (n:`{scratch_ws}`) DETACH DELETE n")
            idx_rows = list(session.run("SHOW INDEXES YIELD name, labelsOrTypes"))
            for row in idx_rows:
                labels = row["labelsOrTypes"] or []
                if scratch_ws in labels:
                    idx_name = row["name"].replace("`", "``")
                    session.run(f"DROP INDEX `{idx_name}` IF EXISTS")
    finally:
        driver.close()


async def run_probe() -> dict[str, Any]:
    cfg = IndexerConfig.from_env()
    scratch_ws = f"{cfg.workspace}_scratch"
    _cleanup_scratch(cfg, scratch_ws)

    os.environ["NEO4J_URI"] = cfg.neo4j_uri
    os.environ["NEO4J_USERNAME"] = cfg.neo4j_username
    os.environ["NEO4J_PASSWORD"] = cfg.neo4j_password
    os.environ["NEO4J_DATABASE"] = cfg.neo4j_database

    embed_log: list[dict[str, Any]] = []
    sem = asyncio.Semaphore(1)

    async def _instrumented_embed(texts: list[str]):
        embed_log.append({"count": len(texts), "previews": [t[:48] for t in texts]})
        async with sem:
            return await asyncio.to_thread(_encode_sync, texts, cfg)

    emb_func = EmbeddingFunc(
        embedding_dim=cfg.embedding_dim,
        max_token_size=cfg.embedding_max_seq_len,
        func=_instrumented_embed,
        model_name="bge-m3",
    )

    rag_scratch = LightRAG(
        working_dir=str(cfg.working_dir),
        workspace=scratch_ws,
        kv_storage="JsonKVStorage",
        vector_storage="NanoVectorDBStorage",
        graph_storage="Neo4JStorage",
        doc_status_storage="JsonDocStatusStorage",
        tokenizer=_get_bge_tokenizer(cfg),
        embedding_func=emb_func,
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
    await rag_scratch.initialize_storages()
    await initialize_pipeline_status(workspace=scratch_ws)

    report: dict[str, Any] = {"scratch_workspace": scratch_ws}
    scratch_dir = cfg.working_dir / scratch_ws

    try:
        entity_name = "TestCase PROBE-001"
        desc_v1 = "TestCase PROBE-001 is a test case for Probe / Baseline check."
        c1_content = "TestCase PROBE-001\ntest_case_id: PROBE-001"
        c2_content = (
            "Screenshot OCR record ocr_v1:ocr_batch_001:record_000001 (lower reliability) "
            "for BUG-PROBE (execution EXEC-PROBE, test case PROBE-001)."
        )
        c1_hash = compute_mdhash_id(c1_content, prefix="chunk-")
        c2_hash = compute_mdhash_id(c2_content, prefix="chunk-")

        # ---- (a) Initial insert + re-sending existing entity with identical description & new chunk ----
        embed_log.clear()
        await rag_scratch.ainsert_custom_kg(
            {
                "chunks": [
                    {
                        "content": c1_content,
                        "source_id": "testcases:PROBE-001",
                        "file_path": "testcases.csv",
                        "chunk_order_index": 0,
                    }
                ],
                "entities": [
                    {
                        "entity_name": entity_name,
                        "entity_type": "TestCase",
                        "description": desc_v1,
                        "source_id": "testcases:PROBE-001",
                        "file_path": "testcases.csv",
                    }
                ],
                "relationships": [],
            },
            full_doc_id="testcases:PROBE-001",
        )
        embeds_step1 = list(embed_log)

        embed_log.clear()
        await rag_scratch.ainsert_custom_kg(
            {
                "chunks": [
                    {
                        "content": c2_content,
                        "source_id": "ocr_v1:ocr_batch_001:record_000001",
                        "file_path": "ocr_batch_001.json",
                        "chunk_order_index": 0,
                    }
                ],
                "entities": [
                    {
                        "entity_name": entity_name,
                        "entity_type": "TestCase",
                        "description": desc_v1,
                        "source_id": "ocr_v1:ocr_batch_001:record_000001",
                        "file_path": "ocr_batch_001.json",
                    }
                ],
                "relationships": [],
            },
            full_doc_id="ocr_v1:ocr_batch_001:record_000001",
        )
        embeds_step2 = list(embed_log)

        node_after_a = await rag_scratch.chunk_entity_relation_graph.get_node(entity_name)
        ent_chunks_after_a = await rag_scratch.entity_chunks.get_by_id(entity_name)
        vdb_ents_after_a = json.loads((scratch_dir / "vdb_entities.json").read_text(encoding="utf-8"))["data"]
        doc_status_count = len(
            json.loads((scratch_dir / "kv_store_doc_status.json").read_text(encoding="utf-8"))
        ) if (scratch_dir / "kv_store_doc_status.json").exists() else 0

        report["probe_a_entity_resend"] = {
            "embeds_on_initial": embeds_step1,
            "embeds_on_resend": embeds_step2,
            "re_embedded_entity_on_resend": any(
                any(p.startswith(entity_name) for p in item["previews"]) for item in embeds_step2
            ),
            "description_byte_identical": (node_after_a or {}).get("description") == desc_v1,
            "neo4j_source_id": (node_after_a or {}).get("source_id"),
            "entity_chunks_kv": ent_chunks_after_a,
            "vdb_entity_count": len(vdb_ents_after_a),
            "vdb_entity_source_id": vdb_ents_after_a[0].get("source_id") if vdb_ents_after_a else None,
            "separator_used": "<SEP>" if "<SEP>" in str((node_after_a or {}).get("source_id", "")) else "unknown",
            "doc_status_records_created": doc_status_count,
        }

        # ---- (b) Inserting identical chunk twice ----
        embed_log.clear()
        await rag_scratch.ainsert_custom_kg(
            {
                "chunks": [
                    {
                        "content": c1_content,
                        "source_id": "testcases:PROBE-001",
                        "file_path": "testcases.csv",
                        "chunk_order_index": 0,
                    }
                ],
                "entities": [],
                "relationships": [],
            }
        )
        embeds_dup_chunk = list(embed_log)
        vdb_chunks_after_b = json.loads((scratch_dir / "vdb_chunks.json").read_text(encoding="utf-8"))["data"]
        kv_chunks_after_b = json.loads((scratch_dir / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
        report["probe_b_duplicate_chunk"] = {
            "embeds_on_duplicate_chunk": embeds_dup_chunk,
            "vdb_chunks_count": len(vdb_chunks_after_b),
            "kv_text_chunks_count": len(kv_chunks_after_b),
            "deduplicated_in_storage": len(vdb_chunks_after_b) == 2 and len(kv_chunks_after_b) == 2,
        }

        # ---- (c) Native deletion check ----
        del_by_alias = await rag_scratch.adelete_by_doc_id("ocr_v1:ocr_batch_001:record_000001")
        del_by_hash = await rag_scratch.adelete_by_doc_id(c2_hash)

        # Also inspect low-level storage delete methods (do not assume they clean Neo4j)
        has_chunks_vdb_delete = hasattr(rag_scratch.chunks_vdb, "delete")
        has_text_chunks_delete = hasattr(rag_scratch.text_chunks, "delete")
        node_after_c = await rag_scratch.chunk_entity_relation_graph.get_node(entity_name)

        report["probe_c_native_deletion"] = {
            "adelete_by_doc_id_alias": {
                "status": del_by_alias.status,
                "status_code": del_by_alias.status_code,
                "message": del_by_alias.message,
            },
            "adelete_by_doc_id_chunk_hash": {
                "status": del_by_hash.status,
                "status_code": del_by_hash.status_code,
                "message": del_by_hash.message,
            },
            "entity_source_id_still_contains_c2": c2_hash in str((node_after_c or {}).get("source_id", "")),
            "storage_level_chunks_vdb_delete_exists": has_chunks_vdb_delete,
            "storage_level_text_chunks_delete_exists": has_text_chunks_delete,
            "native_doc_deletion_works_for_ainsert_custom_kg": (
                del_by_alias.status == "success" or del_by_hash.status == "success"
            ),
        }

        # ---- (d) Main workspace + scratch workspace in one process (read-only on main) ----
        rag_main = LightRAG(
            working_dir=str(cfg.working_dir),
            workspace=cfg.workspace,
            kv_storage="JsonKVStorage",
            vector_storage="NanoVectorDBStorage",
            graph_storage="Neo4JStorage",
            doc_status_storage="JsonDocStatusStorage",
            tokenizer=_get_bge_tokenizer(cfg),
            embedding_func=emb_func,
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
        await rag_main.initialize_storages()
        await initialize_pipeline_status(workspace=cfg.workspace)
        try:
            main_probe = await rag_main.chunk_entity_relation_graph.get_node("TestCase PROBE-001")
            scratch_probe = await rag_scratch.chunk_entity_relation_graph.get_node("TestCase PROBE-001")
            main_real = await rag_main.chunk_entity_relation_graph.get_node("Defect BUG-000001")
            scratch_real = await rag_scratch.chunk_entity_relation_graph.get_node("Defect BUG-000001")
            ctx_main = str(
                await rag_main.aquery(
                    "Defect BUG-000001",
                    param=QueryParam(
                        mode="mix",
                        only_need_context=True,
                        hl_keywords=["Defect"],
                        ll_keywords=["Defect BUG-000001"],
                        enable_rerank=False,
                    ),
                )
            )
            report["probe_d_multi_workspace_isolation"] = {
                "main_has_scratch_entity": main_probe is not None,
                "scratch_has_scratch_entity": scratch_probe is not None,
                "main_has_real_defect": main_real is not None,
                "scratch_has_real_defect": scratch_real is not None,
                "main_mix_context_has_real_defect": "Defect BUG-000001" in ctx_main,
                "main_mix_context_has_scratch_entity": "PROBE-001" in ctx_main,
            }
        finally:
            await rag_main.finalize_storages()
    finally:
        await rag_scratch.finalize_storages()
        _cleanup_scratch(cfg, scratch_ws)

    return report


def main() -> int:
    report = asyncio.run(run_probe())
    print("=== LightRAG Semantics Probe Report ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
