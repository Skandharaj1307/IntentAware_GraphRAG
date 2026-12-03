"""LightRAG initialization, BGE-M3 embedding function, batched custom_kg ingestion, and pilot verification."""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import hashlib
import json
import os
import shutil
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import psutil
import torch
from dotenv import load_dotenv
from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import EmbeddingFunc, Tokenizer
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from src.knowledge_graph.kg_builder import load_processed_kg, to_lightrag_custom_kg
from src.llm.endpoint import OllamaSettings, _normalize_ollama_host, build_lightrag_llm


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Module-level BGE-M3 singleton and concurrency lock (Section 9.2)
_BGE_MODEL: SentenceTransformer | None = None
_BGE_TOKENIZER: Tokenizer | None = None
_EMBED_SEMAPHORE: asyncio.Semaphore | None = None


class _HFTokenizerAdapter:
    """Thread-safe, deepcopy-safe adapter for LightRAG's Tokenizer wrapper."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        self._lock = threading.Lock()

    def encode(self, content: str) -> list[int]:
        with self._lock:
            # LightRAG counts the full text before fitting its prompt. This tokenizer
            # does not feed the embedding model, which applies its own truncation.
            return self._tok.encode(content, add_special_tokens=False, truncation=False, verbose=False)

    def decode(self, tokens: list[int]) -> str:
        with self._lock:
            return self._tok.decode(tokens, skip_special_tokens=True)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_HFTokenizerAdapter":
        return self


def _get_bge_tokenizer(cfg: IndexerConfig) -> Tokenizer:
    global _BGE_TOKENIZER
    if _BGE_TOKENIZER is not None:
        return _BGE_TOKENIZER
    try:
        hf_tok = AutoTokenizer.from_pretrained(cfg.embedding_model, local_files_only=True)
    except Exception:
        hf_tok = AutoTokenizer.from_pretrained(cfg.embedding_model)
    _BGE_TOKENIZER = Tokenizer(cfg.embedding_model, _HFTokenizerAdapter(hf_tok))
    return _BGE_TOKENIZER


@dataclass(slots=True)
class IndexerConfig:
    embedding_model: str
    embedding_dim: int
    embedding_max_seq_len: int
    embedding_batch_size: int
    embedding_device: str
    embedding_fp16: bool
    embedding_normalize: bool
    working_dir: Path
    workspace: str
    processed_dir: Path
    ingestion_batch_size: int
    resume_ingestion: bool
    cosine_better_than_threshold: float
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    ollama_host: str
    ollama_model: str
    ollama_temperature: float
    top_k: int
    chunk_top_k: int

    @classmethod
    def from_env(cls) -> "IndexerConfig":
        load_dotenv(PROJECT_ROOT / ".env")
        working_raw = Path(os.getenv("WORKING_DIR", "./rag_storage"))
        working_dir = working_raw.resolve() if working_raw.is_absolute() else (PROJECT_ROOT / working_raw).resolve()
        proc_raw = Path(os.getenv("PROCESSED_DIR", "./processed"))
        processed_dir = proc_raw.resolve() if proc_raw.is_absolute() else (PROJECT_ROOT / proc_raw).resolve()
        return cls(
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "1024")),
            embedding_max_seq_len=int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512")),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
            embedding_device=os.getenv("EMBEDDING_DEVICE", "cuda"),
            embedding_fp16=os.getenv("EMBEDDING_FP16", "true").lower() == "true",
            embedding_normalize=os.getenv("EMBEDDING_NORMALIZE", "true").lower() == "true",
            working_dir=working_dir,
            workspace=os.getenv("WORKSPACE", "prism_qa"),
            processed_dir=processed_dir,
            ingestion_batch_size=int(os.getenv("INGESTION_BATCH_SIZE", "500")),
            resume_ingestion=os.getenv("RESUME_INGESTION", "true").lower() == "true",
            cosine_better_than_threshold=float(os.getenv("COSINE_BETTER_THAN_THRESHOLD", "0.2")),
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            ollama_host=os.getenv("OLLAMA_HOST", "").strip(),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
            ollama_temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.1")),
            top_k=int(os.getenv("TOP_K", "20")),
            chunk_top_k=int(os.getenv("CHUNK_TOP_K", "10")),
        )


def _get_bge_model(cfg: IndexerConfig) -> SentenceTransformer:
    global _BGE_MODEL
    if _BGE_MODEL is not None:
        return _BGE_MODEL

    cuda_available = torch.cuda.is_available()
    device = cfg.embedding_device
    if device == "cuda" and not cuda_available:
        print("[BGE-M3] WARNING: CUDA unavailable; falling back to CPU.")
        device = "cpu"

    use_fp16 = cfg.embedding_fp16 and device == "cuda"
    model_kwargs: dict[str, Any] = {}
    if use_fp16:
        model_kwargs["torch_dtype"] = torch.float16

    try:
        model = SentenceTransformer(
            cfg.embedding_model,
            device=device,
            model_kwargs=model_kwargs,
            local_files_only=True,
        )
    except Exception:
        model = SentenceTransformer(
            cfg.embedding_model,
            device=device,
            model_kwargs=model_kwargs,
        )

    model.max_seq_length = cfg.embedding_max_seq_len
    _BGE_MODEL = model
    print(f"[BGE-M3] Loaded {cfg.embedding_model} on {device} (fp16={use_fp16}, max_seq={cfg.embedding_max_seq_len})")
    return _BGE_MODEL


def _encode_sync(texts: list[str], cfg: IndexerConfig) -> np.ndarray:
    model = _get_bge_model(cfg)
    batch_size = cfg.embedding_batch_size
    while True:
        try:
            with torch.inference_mode():
                vecs = model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=cfg.embedding_normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            arr = np.asarray(vecs, dtype=np.float32)
            if arr.ndim != 2 or arr.shape != (len(texts), cfg.embedding_dim):
                raise ValueError(
                    f"Embedding shape mismatch: got {arr.shape}, expected ({len(texts)}, {cfg.embedding_dim})"
                )
            return arr
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size > 8:
                print(f"[BGE-M3] CUDA OOM at batch_size={batch_size}; retrying with batch_size=8.")
                batch_size = 8
                continue
            raise


def build_embedding_func(cfg: IndexerConfig) -> EmbeddingFunc:
    """Create LightRAG EmbeddingFunc wrapping local BGE-M3 with bounded concurrency."""
    global _EMBED_SEMAPHORE
    if _EMBED_SEMAPHORE is None:
        _EMBED_SEMAPHORE = asyncio.Semaphore(1)

    async def _embed(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, cfg.embedding_dim), dtype=np.float32)
        assert _EMBED_SEMAPHORE is not None
        async with _EMBED_SEMAPHORE:
            return await asyncio.to_thread(_encode_sync, texts, cfg)

    return EmbeddingFunc(
        embedding_dim=cfg.embedding_dim,
        max_token_size=cfg.embedding_max_seq_len,
        func=_embed,
        model_name="bge-m3",
    )


def build_llm_func_and_kwargs(cfg: IndexerConfig):
    """Build LightRAG (llm_model_func, llm_model_kwargs) via centralized src.llm.endpoint."""
    base = OllamaSettings.from_env()
    settings = OllamaSettings(
        host=_normalize_ollama_host(cfg.ollama_host),
        raw_host=cfg.ollama_host,
        model=cfg.ollama_model,
        num_ctx=base.num_ctx,
        temperature=cfg.ollama_temperature,
        seed=base.seed,
        timeout_seconds=base.timeout_seconds,
        max_retries=base.max_retries,
        cache_dir=cfg.processed_dir / "llm_cache",
    )
    return build_lightrag_llm(settings)


def build_llm_model_func(cfg: IndexerConfig):
    """Provide Ollama LLM wrapper for query time via centralized src.llm.endpoint."""
    llm_func, _ = build_llm_func_and_kwargs(cfg)
    return llm_func


def create_lightrag_instance(
    cfg: IndexerConfig,
    *,
    workspace_override: str | None = None,
    allow_llm: bool = True,
    llm_binding: tuple[Any, dict[str, Any]] | None = None,
    enable_llm_cache: bool = True,
) -> LightRAG:
    """Instantiate LightRAG 1.5.8 with Neo4JStorage and NanoVectorDBStorage."""
    cfg.working_dir.mkdir(parents=True, exist_ok=True)
    # Neo4JStorage reads credentials from os.environ.
    os.environ["NEO4J_URI"] = cfg.neo4j_uri
    os.environ["NEO4J_USERNAME"] = cfg.neo4j_username
    os.environ["NEO4J_PASSWORD"] = cfg.neo4j_password
    os.environ["NEO4J_DATABASE"] = cfg.neo4j_database
    if allow_llm:
        llm_func, llm_kwargs = llm_binding if llm_binding is not None else build_llm_func_and_kwargs(cfg)
    else:
        async def llm_disabled(*args: Any, **kwargs: Any) -> str:
            raise RuntimeError("LLM calls are disabled during native SRS insertion")

        llm_func, llm_kwargs = llm_disabled, {}

    return LightRAG(
        working_dir=str(cfg.working_dir),
        workspace=workspace_override if workspace_override is not None else cfg.workspace,
        kv_storage="JsonKVStorage",
        vector_storage="NanoVectorDBStorage",
        graph_storage="Neo4JStorage",
        doc_status_storage="JsonDocStatusStorage",
        tokenizer=_get_bge_tokenizer(cfg),
        embedding_func=build_embedding_func(cfg),
        embedding_batch_num=cfg.embedding_batch_size,
        embedding_func_max_async=1,
        llm_model_func=llm_func,
        llm_model_kwargs=llm_kwargs,
        llm_model_name=cfg.ollama_model,
        enable_llm_cache=enable_llm_cache,
        top_k=cfg.top_k,
        chunk_top_k=cfg.chunk_top_k,
        cosine_better_than_threshold=cfg.cosine_better_than_threshold,
        vector_db_storage_cls_kwargs={
            "cosine_better_than_threshold": cfg.cosine_better_than_threshold
        },
        auto_manage_storages_states=False,
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _compute_dataset_fingerprint(processed_dir: Path) -> str:
    h = hashlib.sha256()
    for fname in ("entities.jsonl", "relationships.jsonl", "chunks.jsonl"):
        h.update(fname.encode("utf-8"))
        h.update(_file_sha256(processed_dir / fname).encode("utf-8"))
    return h.hexdigest()


def _compute_config_fingerprint(cfg: IndexerConfig) -> str:
    payload = {
        "embedding_model": cfg.embedding_model,
        "embedding_dim": cfg.embedding_dim,
        "embedding_max_seq_len": cfg.embedding_max_seq_len,
        "workspace": cfg.workspace,
        "ingestion_batch_size": cfg.ingestion_batch_size,
        "cosine_better_than_threshold": cfg.cosine_better_than_threshold,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _partition_custom_kg_batches(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Partition KG into chunk-anchored batches so every chunk/entity/relationship inserts once."""
    order_rank = {"testcase": 0, "test_execution": 1, "defect": 2, "failure_log": 3}
    ordered_chunks = sorted(
        chunks,
        key=lambda c: (order_rank.get(c.get("record_kind", ""), 9), c["source_id"]),
    )

    entities_by_sid: dict[str, list[dict[str, Any]]] = {}
    for ent in entities:
        entities_by_sid.setdefault(ent["source_id"], []).append(ent)

    rels_by_sid: dict[str, list[dict[str, Any]]] = {}
    for rel in relationships:
        rels_by_sid.setdefault(rel["source_id"], []).append(rel)

    batches: list[dict[str, Any]] = []
    for start in range(0, len(ordered_chunks), batch_size):
        chunk_slice = ordered_chunks[start : start + batch_size]
        sids = [c["source_id"] for c in chunk_slice]
        batch_entities: list[dict[str, Any]] = []
        batch_rels: list[dict[str, Any]] = []
        for sid in sids:
            batch_entities.extend(entities_by_sid.get(sid, []))
            batch_rels.extend(rels_by_sid.get(sid, []))

        batches.append(
            {
                "batch_id": f"batch_{len(batches) + 1:04d}",
                "source_record_ids": sids,
                "custom_kg": to_lightrag_custom_kg(batch_entities, batch_rels, chunk_slice),
            }
        )
    return batches


def _load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_ingestion(
    cfg: IndexerConfig,
    *,
    force_reindex: bool = False,
) -> dict[str, Any]:
    """Ingest processed/*.jsonl into LightRAG in batches with manifest & resume."""
    data = load_processed_kg(cfg.processed_dir)
    batches = _partition_custom_kg_batches(
        data["entities"],
        data["relationships"],
        data["chunks"],
        cfg.ingestion_batch_size,
    )

    dataset_fp = _compute_dataset_fingerprint(cfg.processed_dir)
    config_fp = _compute_config_fingerprint(cfg)
    manifest_path = cfg.processed_dir / "ingestion_manifest.json"
    existing_manifest = _load_manifest(manifest_path)

    if existing_manifest and not force_reindex and cfg.resume_ingestion:
        prev_emb = existing_manifest.get("embedding_spec")
        cur_emb = {"model": cfg.embedding_model, "dim": cfg.embedding_dim}
        if prev_emb and prev_emb != cur_emb:
            raise ValueError(
                f"Embedding model/dim changed ({prev_emb} -> {cur_emb}); "
                "rebuild vector storage from scratch before ingesting (Section 9.4)."
            )

    can_resume = (
        bool(existing_manifest)
        and not force_reindex
        and cfg.resume_ingestion
        and existing_manifest.get("dataset_fingerprint") == dataset_fp
        and existing_manifest.get("config_fingerprint") == config_fp
    )

    if can_resume:
        manifest = existing_manifest
        assert manifest is not None
    else:
        manifest = {
            "workspace": cfg.workspace,
            "dataset_fingerprint": dataset_fp,
            "config_fingerprint": config_fp,
            "embedding_spec": {"model": cfg.embedding_model, "dim": cfg.embedding_dim},
            "total_batches": len(batches),
            "totals": {
                "entities": len(data["entities"]),
                "relationships": len(data["relationships"]),
                "chunks": len(data["chunks"]),
            },
            "batches": {
                b["batch_id"]: {
                    "batch_id": b["batch_id"],
                    "status": "pending",
                    "source_record_ids": b["source_record_ids"],
                    "counts": {
                        "chunks": len(b["custom_kg"]["chunks"]),
                        "entities": len(b["custom_kg"]["entities"]),
                        "relationships": len(b["custom_kg"]["relationships"]),
                    },
                    "completed_at": None,
                    "duration_seconds": None,
                    "error": None,
                }
                for b in batches
            },
        }
        _save_manifest(manifest_path, manifest)

    rag = create_lightrag_instance(cfg)
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=cfg.workspace)

    proc = psutil.Process()
    t_total_start = time.perf_counter()
    batch_metrics: list[dict[str, Any]] = []
    skipped = 0
    executed = 0

    try:
        for b in batches:
            bid = b["batch_id"]
            b_state = manifest["batches"][bid]
            if can_resume and b_state.get("status") == "completed":
                skipped += 1
                continue

            b_state["status"] = "in_progress"
            b_state["error"] = None
            _save_manifest(manifest_path, manifest)

            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            try:
                await rag.ainsert_custom_kg(b["custom_kg"])
                # Confirm vector VDB and KV persistence landed on disk
                await rag.entities_vdb.index_done_callback()
                await rag.relationships_vdb.index_done_callback()
                await rag.chunks_vdb.index_done_callback()
            except Exception as exc:
                b_state["status"] = "failed"
                b_state["error"] = f"{type(exc).__name__}: {exc}"
                _save_manifest(manifest_path, manifest)
                raise

            dt = time.perf_counter() - t0
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            gpu_peak_mb = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )
            b_state["status"] = "completed"
            b_state["completed_at"] = datetime.now(timezone.utc).isoformat()
            b_state["duration_seconds"] = round(dt, 3)
            _save_manifest(manifest_path, manifest)
            executed += 1

            metric = {
                "batch_id": bid,
                "chunks": len(b["custom_kg"]["chunks"]),
                "entities": len(b["custom_kg"]["entities"]),
                "relationships": len(b["custom_kg"]["relationships"]),
                "seconds": round(dt, 2),
                "rss_mb": round(rss_mb, 1),
                "gpu_peak_mb": round(gpu_peak_mb, 1),
            }
            batch_metrics.append(metric)
            print(f"[Batch {bid}] {metric}", flush=True)
            gc.collect()
    finally:
        await rag.finalize_storages()

    total_seconds = time.perf_counter() - t_total_start
    return {
        "manifest_path": str(manifest_path),
        "batches_total": len(batches),
        "batches_executed": executed,
        "batches_skipped_resumed": skipped,
        "total_seconds": round(total_seconds, 2),
        "batch_metrics": batch_metrics,
        "totals": manifest["totals"],
    }


async def run_reinsertion_test(cfg: IndexerConfig) -> dict[str, Any]:
    """Insert one test entity twice with different descriptions via ainsert_custom_kg and report merge behavior."""
    test_ws = f"{cfg.workspace}_reinsert_test"
    ws_dir = cfg.working_dir / test_ws
    if ws_dir.exists():
        shutil.rmtree(ws_dir)

    rag = create_lightrag_instance(cfg, workspace_override=test_ws)
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=test_ws)

    entity_name = "TestCase __REINSERT_PROBE__"
    try:
        kg_1 = {
            "chunks": [
                {
                    "content": "TestCase __REINSERT_PROBE__ first evidence record.",
                    "source_id": "testcases:REINSERT_1",
                    "file_path": "reinsert_1.csv",
                    "chunk_order_index": 0,
                }
            ],
            "entities": [
                {
                    "entity_name": entity_name,
                    "entity_type": "TestCase",
                    "description": "TestCase __REINSERT_PROBE__ FIRST description.",
                    "source_id": "testcases:REINSERT_1",
                    "file_path": "reinsert_1.csv",
                }
            ],
            "relationships": [],
        }
        kg_2 = {
            "chunks": [
                {
                    "content": "TestCase __REINSERT_PROBE__ second evidence record.",
                    "source_id": "testcases:REINSERT_2",
                    "file_path": "reinsert_2.csv",
                    "chunk_order_index": 0,
                }
            ],
            "entities": [
                {
                    "entity_name": entity_name,
                    "entity_type": "TestCase",
                    "description": "TestCase __REINSERT_PROBE__ SECOND description.",
                    "source_id": "testcases:REINSERT_2",
                    "file_path": "reinsert_2.csv",
                }
            ],
            "relationships": [],
        }

        await rag.ainsert_custom_kg(kg_1)
        await rag.ainsert_custom_kg(kg_2)
        node_after = await rag.chunk_entity_relation_graph.get_node(entity_name)
        vdb_data = json.loads((ws_dir / "vdb_entities.json").read_text(encoding="utf-8"))
        vdb_records = vdb_data.get("data", [])
        vdb_desc = vdb_records[0].get("description") if vdb_records else None
        vdb_src = vdb_records[0].get("source_id") if vdb_records else None
    finally:
        await rag.finalize_storages()
        # Clean temporary Neo4j nodes and disk workspace for the probe
        driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password))
        try:
            with driver.session(database=cfg.neo4j_database) as session:
                session.run(f"MATCH (n:`{test_ws}`) DETACH DELETE n")
        finally:
            driver.close()
        if ws_dir.exists():
            shutil.rmtree(ws_dir)

    return {
        "entity_name": entity_name,
        "neo4j_description_after": node_after.get("description") if node_after else None,
        "neo4j_source_id_after": node_after.get("source_id") if node_after else None,
        "vdb_entity_count": len(vdb_records),
        "vdb_description_after": vdb_desc,
        "vdb_source_id_after": vdb_src,
    }


def _decode_nvdb_matrix(vdb_json: dict[str, Any]) -> tuple[int, int, str]:
    """Decode NanoVectorDB base64 matrix and return (rows, dim, dtype_name)."""
    dim = int(vdb_json["embedding_dim"])
    raw = base64.b64decode(vdb_json["matrix"])
    arr = np.frombuffer(raw, dtype=np.float32)
    rows = len(arr) // dim if dim else 0
    return rows, dim, str(arr.dtype)


async def verify_pilot(cfg: IndexerConfig, ingest_stats: dict[str, Any]) -> dict[str, Any]:
    """Run Section 9.5 and Section 13.2 verifications against Neo4j, NanoVectorDB, and native aquery."""
    ws_dir = cfg.working_dir / cfg.workspace
    processed = load_processed_kg(cfg.processed_dir)

    vdb_summary: dict[str, Any] = {}
    vdb_entities_data: list[dict[str, Any]] = []
    for kind, fname in (
        ("entities", "vdb_entities.json"),
        ("relationships", "vdb_relationships.json"),
        ("chunks", "vdb_chunks.json"),
    ):
        fpath = ws_dir / fname
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        rows = payload.get("data", [])
        mat_rows, mat_dim, mat_dtype = _decode_nvdb_matrix(payload)
        if kind == "entities":
            vdb_entities_data = rows
        vdb_summary[kind] = {
            "file": str(fpath),
            "size_kb": round(fpath.stat().st_size / 1024, 1),
            "record_count": len(rows),
            "matrix_rows": mat_rows,
            "vector_dim": mat_dim,
            "matrix_dtype": mat_dtype,
        }

    # Neo4j counts & 3 sampled entities check
    sampled_entities = [
        next(e for e in processed["entities"] if e["entity_type"] == "Defect"),
        next(e for e in processed["entities"] if e["entity_type"] == "TestCase"),
        next(e for e in processed["entities"] if e["entity_type"] == "Module"),
    ]
    vdb_by_name = {row["entity_name"]: row for row in vdb_entities_data}

    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password))
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            neo_nodes = session.run(f"MATCH (n:`{cfg.workspace}`) RETURN count(n) AS c").single()["c"]
            neo_rels = session.run(
                f"MATCH (n:`{cfg.workspace}`)-[r]->(m:`{cfg.workspace}`) RETURN count(r) AS c"
            ).single()["c"]
            sample_matches: list[dict[str, Any]] = []
            for ent in sampled_entities:
                ename = ent["entity_name"]
                rec = session.run(
                    f"MATCH (n:`{cfg.workspace}` {{entity_id: $name}}) RETURN n.entity_id AS eid",
                    name=ename,
                ).single()
                neo_name = rec["eid"] if rec else None
                vdb_name = vdb_by_name.get(ename, {}).get("entity_name")
                sample_matches.append(
                    {
                        "entity_name": ename,
                        "in_vdb": vdb_name == ename,
                        "in_neo4j": neo_name == ename,
                    }
                )
    finally:
        driver.close()

    # Native LightRAG aquery context-only lookup test (Section 9.5 #4 & Section 13.2 mix context size)
    rag = create_lightrag_instance(cfg)
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=cfg.workspace)
    lookup_results: list[dict[str, Any]] = []
    try:
        for ent in sampled_entities:
            ename = ent["entity_name"]
            # Supply explicit keywords so mix context retrieval runs cleanly without an Ollama host
            param = QueryParam(
                mode="mix",
                only_need_context=True,
                top_k=cfg.top_k,
                chunk_top_k=cfg.chunk_top_k,
                hl_keywords=[ent["entity_type"], ename],
                ll_keywords=[ename],
                enable_rerank=False,
            )
            ctx = await rag.aquery(ent["description"], param=param)
            ctx_str = str(ctx)
            lookup_results.append(
                {
                    "entity_name": ename,
                    "found_in_context": ename in ctx_str,
                    "context_chars": len(ctx_str),
                }
            )
    finally:
        await rag.finalize_storages()

    # Description stats & examples (Section 13.2)
    tc_lens = [len(e["description"]) for e in processed["entities"] if e["entity_type"] == "TestCase"]
    row_examples = [
        next(e["description"] for e in processed["entities"] if e["entity_type"] == et)
        for et in ("TestCase", "TestExecution", "Defect")
    ]
    shared_examples = [
        next(e["description"] for e in processed["entities"] if e["entity_type"] == et)
        for et in ("Module", "Build", "ErrorSignature")
    ]
    rel_examples = [r["description"] for r in processed["relationships"][:3]]

    entity_counts = dict(sorted(Counter(e["entity_type"] for e in processed["entities"]).items()))
    chunks_over_limit = sum(
        1 for c in processed["chunks"] if (c.get("token_count") or 0) > cfg.embedding_max_seq_len
    )

    # Full-load (65,000 records) projection from pilot (2,171 chunks)
    scale = 65000.0 / max(1, len(processed["chunks"]))
    pilot_vdb_mb = sum(v["size_kb"] for v in vdb_summary.values()) / 1024.0
    projected_vdb_mb = round(pilot_vdb_mb * scale, 1)

    return {
        "vdb": vdb_summary,
        "neo4j": {"nodes": neo_nodes, "relationships": neo_rels},
        "sample_entity_matches": sample_matches,
        "aquery_mix_context_checks": lookup_results,
        "entity_counts_by_type": entity_counts,
        "testcase_desc_chars": {
            "median": round(median(tc_lens), 1),
            "max": max(tc_lens),
        },
        "chunks_over_token_limit": chunks_over_limit,
        "row_description_examples": row_examples,
        "shared_description_examples": shared_examples,
        "relationship_description_examples": rel_examples,
        "pilot_vdb_total_mb": round(pilot_vdb_mb, 2),
        "projected_full_vdb_mb": projected_vdb_mb,
        "ingest_seconds": ingest_stats["total_seconds"],
        "projected_full_ingest_minutes": round((ingest_stats["total_seconds"] * scale) / 60.0, 2),
    }


OCR_CHUNK_FORMAT_VERSION = "v1"


@dataclass(slots=True)
class OcrSettings:
    ocr_dir: Path
    ocr_data_version: str
    ocr_workspace: str

    @classmethod
    def from_env(cls) -> "OcrSettings":
        load_dotenv(PROJECT_ROOT / ".env")
        raw_dir = os.getenv("OCR_DIR", "").strip()
        if not raw_dir:
            raise ValueError("OCR_DIR must be set in .env")
        p = Path(raw_dir)
        ocr_dir = p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()
        version = os.getenv("OCR_DATA_VERSION", "v1").strip()
        ws = os.getenv("OCR_WORKSPACE", "prism_qa_ocr").strip()
        if not version or not ws:
            raise ValueError("OCR_DATA_VERSION and OCR_WORKSPACE must be non-empty in .env")
        return cls(ocr_dir=ocr_dir, ocr_data_version=version, ocr_workspace=ws)


def _compute_ocr_source_hashes(ocr_dir: Path) -> tuple[dict[str, str], str]:
    file_hashes: dict[str, str] = {}
    h = hashlib.sha256()
    for path in sorted(ocr_dir.glob("ocr_batch_*.json")):
        digest = _file_sha256(path)
        file_hashes[path.name] = digest
        h.update(path.name.encode("utf-8"))
        h.update(digest.encode("utf-8"))
    return file_hashes, h.hexdigest()


def _compute_ocr_config_fingerprint(cfg: IndexerConfig, ocr_cfg: OcrSettings) -> str:
    payload = {
        "embedding_model": cfg.embedding_model,
        "embedding_dim": cfg.embedding_dim,
        "embedding_max_seq_len": cfg.embedding_max_seq_len,
        "chunk_format_version": OCR_CHUNK_FORMAT_VERSION,
        "ocr_data_version": ocr_cfg.ocr_data_version,
        "ocr_workspace": ocr_cfg.ocr_workspace,
        "cosine_better_than_threshold": cfg.cosine_better_than_threshold,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _read_ocr_store_counts(ws_dir: Path) -> dict[str, int]:
    vdb_path = ws_dir / "vdb_chunks.json"
    kv_path = ws_dir / "kv_store_text_chunks.json"
    vdb_count = len(json.loads(vdb_path.read_text(encoding="utf-8")).get("data", [])) if vdb_path.exists() else 0
    kv_count = len(json.loads(kv_path.read_text(encoding="utf-8"))) if kv_path.exists() else 0
    return {"vdb_chunks": vdb_count, "kv_text_chunks": kv_count}


async def ingest_ocr(
    cfg: IndexerConfig,
    *,
    ocr_cfg: OcrSettings | None = None,
    force_rebuild: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest processed/ocr_chunks.jsonl into the separate OCR_WORKSPACE (chunks only, idempotent)."""
    from src.knowledge_graph.kg_builder import load_processed_ocr_chunks, to_lightrag_ocr_custom_kg

    resolved_ocr = ocr_cfg or OcrSettings.from_env()
    if resolved_ocr.ocr_workspace == cfg.workspace:
        raise ValueError(
            f"Refusing to run OCR ingestion into main workspace '{cfg.workspace}'. "
            "OCR_WORKSPACE must be separate."
        )

    all_chunks = load_processed_ocr_chunks(cfg.processed_dir)
    source_file_hashes, dataset_fp = _compute_ocr_source_hashes(resolved_ocr.ocr_dir)
    config_fp = _compute_ocr_config_fingerprint(cfg, resolved_ocr)
    manifest_path = cfg.processed_dir / "ocr_ingestion_manifest.json"
    existing_manifest = _load_manifest(manifest_path)

    if existing_manifest and not force_rebuild:
        prev_emb = existing_manifest.get("embedding_spec")
        cur_emb = {"model": cfg.embedding_model, "dim": cfg.embedding_dim}
        if prev_emb and prev_emb != cur_emb:
            raise ValueError(
                f"OCR embedding model/dim changed ({prev_emb} -> {cur_emb}); "
                "reset the OCR workspace before ingesting."
            )

    can_reuse_completed = (
        bool(existing_manifest)
        and not force_rebuild
        and cfg.resume_ingestion
        and existing_manifest.get("config_fingerprint") == config_fp
        and existing_manifest.get("dataset_fingerprint") == dataset_fp
    )

    if can_reuse_completed:
        manifest = existing_manifest
        assert manifest is not None
        completed_ids = set(manifest.get("completed_source_ids", []))
    else:
        manifest = {
            "ocr_workspace": resolved_ocr.ocr_workspace,
            "ocr_data_version": resolved_ocr.ocr_data_version,
            "chunk_format_version": OCR_CHUNK_FORMAT_VERSION,
            "dataset_fingerprint": dataset_fp,
            "source_file_hashes": source_file_hashes,
            "config_fingerprint": config_fp,
            "embedding_spec": {"model": cfg.embedding_model, "dim": cfg.embedding_dim},
            "completed_source_ids": [],
            "batches": {},
        }
        completed_ids = set()

    pending_chunks = [c for c in all_chunks if c["source_id"] not in completed_ids]
    batch_size = cfg.ingestion_batch_size
    planned_batches: list[list[dict[str, Any]]] = [
        pending_chunks[i : i + batch_size] for i in range(0, len(pending_chunks), batch_size)
    ]

    plan = {
        "ocr_workspace": resolved_ocr.ocr_workspace,
        "ocr_data_version": resolved_ocr.ocr_data_version,
        "total_chunks_in_jsonl": len(all_chunks),
        "already_completed_skipped": len(all_chunks) - len(pending_chunks),
        "pending_chunks": len(pending_chunks),
        "pending_batches": len(planned_batches),
        "batch_size": batch_size,
        "dry_run": dry_run,
    }
    print("[OCR Plan]", json.dumps(plan, indent=2), flush=True)

    if dry_run or not planned_batches:
        if not dry_run and not manifest_path.exists():
            _save_manifest(manifest_path, manifest)
        return {
            **plan,
            "manifest_path": str(manifest_path),
            "batches_executed": 0,
            "total_seconds": 0.0,
            "batch_metrics": [],
        }

    _save_manifest(manifest_path, manifest)
    rag = create_lightrag_instance(cfg, workspace_override=resolved_ocr.ocr_workspace)
    await rag.initialize_storages()
    await initialize_pipeline_status(workspace=resolved_ocr.ocr_workspace)

    ws_dir = cfg.working_dir / resolved_ocr.ocr_workspace
    proc = psutil.Process()
    t_start = time.perf_counter()
    batch_metrics: list[dict[str, Any]] = []
    executed = 0

    try:
        for idx, chunk_slice in enumerate(planned_batches, start=1):
            bid = f"ocr_batch_{len(manifest['batches']) + 1:04d}"
            sids = [c["source_id"] for c in chunk_slice]
            manifest["batches"][bid] = {
                "batch_id": bid,
                "status": "in_progress",
                "chunk_count": len(chunk_slice),
                "source_record_ids": sids,
                "completed_at": None,
                "duration_seconds": None,
                "error": None,
            }
            _save_manifest(manifest_path, manifest)

            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            try:
                before_counts = _read_ocr_store_counts(ws_dir)
                await rag.ainsert_custom_kg(to_lightrag_ocr_custom_kg(chunk_slice))
                await rag.chunks_vdb.index_done_callback()
                after_counts = _read_ocr_store_counts(ws_dir)
                expected_min = len(completed_ids) + len(sids)
                if after_counts["vdb_chunks"] < expected_min or after_counts["kv_text_chunks"] < expected_min:
                    raise RuntimeError(
                        f"OCR flush verification failed after {bid}: "
                        f"before={before_counts}, after={after_counts}, expected_min={expected_min}"
                    )
            except Exception as exc:
                manifest["batches"][bid]["status"] = "failed"
                manifest["batches"][bid]["error"] = f"{type(exc).__name__}: {exc}"
                _save_manifest(manifest_path, manifest)
                raise

            dt = time.perf_counter() - t0
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            gpu_peak_mb = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )
            completed_ids.update(sids)
            manifest["completed_source_ids"] = sorted(completed_ids)
            manifest["batches"][bid]["status"] = "completed"
            manifest["batches"][bid]["completed_at"] = datetime.now(timezone.utc).isoformat()
            manifest["batches"][bid]["duration_seconds"] = round(dt, 3)
            _save_manifest(manifest_path, manifest)
            executed += 1

            metric = {
                "batch_id": bid,
                "chunks": len(chunk_slice),
                "vdb_chunks_total": after_counts["vdb_chunks"],
                "seconds": round(dt, 2),
                "rss_mb": round(rss_mb, 1),
                "gpu_peak_mb": round(gpu_peak_mb, 1),
            }
            batch_metrics.append(metric)
            print(f"[OCR {bid}] {metric}", flush=True)
            gc.collect()
    finally:
        await rag.finalize_storages()

    return {
        **plan,
        "manifest_path": str(manifest_path),
        "batches_executed": executed,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "batch_metrics": batch_metrics,
    }


def verify_ocr_workspace(cfg: IndexerConfig, ocr_cfg: OcrSettings | None = None) -> dict[str, Any]:
    """Verify OCR workspace counts/dimensions and confirm main workspace Neo4j counts are unchanged."""
    resolved_ocr = ocr_cfg or OcrSettings.from_env()
    ws_dir = cfg.working_dir / resolved_ocr.ocr_workspace
    vdb_path = ws_dir / "vdb_chunks.json"
    kv_path = ws_dir / "kv_store_text_chunks.json"
    vdb_payload = json.loads(vdb_path.read_text(encoding="utf-8")) if vdb_path.exists() else {"data": [], "embedding_dim": 0, "matrix": ""}
    vdb_rows = vdb_payload.get("data", [])
    mat_rows, mat_dim, mat_dtype = _decode_nvdb_matrix(vdb_payload) if vdb_rows else (0, 0, "none")
    kv_count = len(json.loads(kv_path.read_text(encoding="utf-8"))) if kv_path.exists() else 0

    driver = GraphDatabase.driver(
        cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password), connection_timeout=10.0
    )
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            ocr_nodes = session.run(f"MATCH (n:`{resolved_ocr.ocr_workspace}`) RETURN count(n) AS c").single()["c"]
            ocr_rels = session.run(
                f"MATCH (n:`{resolved_ocr.ocr_workspace}`)-[r]->(m:`{resolved_ocr.ocr_workspace}`) RETURN count(r) AS c"
            ).single()["c"]
            main_nodes = session.run(f"MATCH (n:`{cfg.workspace}`) RETURN count(n) AS c").single()["c"]
            main_rels = session.run(
                f"MATCH (n:`{cfg.workspace}`)-[r]->(m:`{cfg.workspace}`) RETURN count(r) AS c"
            ).single()["c"]
    finally:
        driver.close()

    return {
        "ocr_workspace": resolved_ocr.ocr_workspace,
        "vdb_chunks": {
            "file": str(vdb_path),
            "size_kb": round(vdb_path.stat().st_size / 1024, 1) if vdb_path.exists() else 0.0,
            "record_count": len(vdb_rows),
            "matrix_rows": mat_rows,
            "vector_dim": mat_dim,
            "matrix_dtype": mat_dtype,
        },
        "kv_text_chunks_count": kv_count,
        "ocr_neo4j": {"nodes": ocr_nodes, "relationships": ocr_rels},
        "main_neo4j": {"workspace": cfg.workspace, "nodes": main_nodes, "relationships": main_rels},
    }


async def _async_main(args: argparse.Namespace) -> int:
    if args.build_full:
        from src.knowledge_graph.kg_builder import build_and_save_kg

        print("=== Building Full 65,000-Record KG JSONL Artifacts ===", flush=True)
        build_and_save_kg(pilot=False, count_tokens=True)

    cfg = IndexerConfig.from_env()
    if args.batch_size is not None:
        cfg.ingestion_batch_size = args.batch_size

    if not args.skip_reinsert_test:
        print("=== Running LightRAG Re-Insertion Test ===", flush=True)
        reinsert = await run_reinsertion_test(cfg)
        print("Re-insertion test:", json.dumps(reinsert, indent=2), flush=True)

    print("\n=== Running Batched Ingestion ===", flush=True)
    ingest_stats = await run_ingestion(cfg, force_reindex=args.force_reindex)
    print(
        "Ingestion summary:",
        json.dumps({k: v for k, v in ingest_stats.items() if k != "batch_metrics"}, indent=2),
        flush=True,
    )

    if not args.skip_verify:
        print("\n=== Running Storage & Query Verification ===", flush=True)
        report = await verify_pilot(cfg, ingest_stats)
        print("Verification report:", json.dumps(report, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PRISM LightRAG KG Indexer")
    parser.add_argument("--build-full", action="store_true", help="Rebuild processed/*.jsonl from full dataset before ingesting.")
    parser.add_argument("--skip-reinsert-test", action="store_true", help="Skip the isolated re-insertion test.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip post-ingestion storage and aquery verification.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override INGESTION_BATCH_SIZE from .env.")
    parser.add_argument("--force-reindex", action="store_true", help="Ignore completed batches in ingestion_manifest.json.")
    srs_mode = parser.add_mutually_exclusive_group()
    srs_mode.add_argument("--srs-dry-run", action="store_true", help="Validate the SRS insertion plan without opening writable storage.")
    srs_mode.add_argument("--srs-insert", action="store_true", help="Validate and insert the approved SRS graph into the configured workspace.")
    args = parser.parse_args()
    if args.srs_dry_run or args.srs_insert:
        from src.rag.srs_ingestion import run_srs_ingestion

        if args.build_full or args.force_reindex:
            parser.error("SRS insertion cannot rebuild or reindex the core workspace")
        cfg = IndexerConfig.from_env()
        if args.batch_size is not None:
            cfg.ingestion_batch_size = args.batch_size
        return asyncio.run(run_srs_ingestion(cfg, dry_run=args.srs_dry_run))
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
