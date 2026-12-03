"""Verify environment, dependencies, BGE-M3, LightRAG APIs, Neo4j, and dataset paths."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLUMN_MAP_PATH = PROJECT_ROOT / "config" / "column_map.yaml"

REQUIRED_ENV_KEYS = (
    "EMBEDDING_MODEL",
    "EMBEDDING_DIM",
    "EMBEDDING_MAX_SEQ_LEN",
    "EMBEDDING_BATCH_SIZE",
    "EMBEDDING_DEVICE",
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "WORKING_DIR",
    "WORKSPACE",
    "DATASET_DIR",
    "PROCESSED_DIR",
    "PILOT_RECORD_LIMIT",
)


def _check_python_and_env() -> list[str]:
    failures: list[str] = []
    print(f"[Python] {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 12):
        failures.append(f"Python >= 3.12 required, found {sys.version.split()[0]}")

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        failures.append(f"Missing .env at {env_path}")
        return failures

    load_dotenv(env_path)
    missing = [k for k in REQUIRED_ENV_KEYS if not os.getenv(k)]
    if missing:
        failures.append(f"Missing required .env keys: {missing}")

    # Report non-secret configuration values
    safe_keys = [
        "EMBEDDING_MODEL",
        "EMBEDDING_DIM",
        "EMBEDDING_MAX_SEQ_LEN",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_DEVICE",
        "EMBEDDING_FP16",
        "EMBEDDING_NORMALIZE",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_DATABASE",
        "LIGHTRAG_GRAPH_STORAGE",
        "LIGHTRAG_VECTOR_STORAGE",
        "LIGHTRAG_KV_STORAGE",
        "LIGHTRAG_DOC_STATUS_STORAGE",
        "WORKING_DIR",
        "WORKSPACE",
        "DATASET_DIR",
        "PROCESSED_DIR",
        "INGESTION_BATCH_SIZE",
        "PILOT_RECORD_LIMIT",
        "PILOT_RANDOM_SEED",
        "DESCRIPTION_FREE_TEXT_MAX_CHARS",
        "COSINE_BETTER_THAN_THRESHOLD",
        "QUERY_MODE",
        "TOP_K",
        "CHUNK_TOP_K",
    ]
    print("[Env] Loaded configuration (secrets omitted):")
    for key in safe_keys:
        print(f"  {key}={os.getenv(key)}")
    print(f"  NEO4J_PASSWORD={'<set>' if os.getenv('NEO4J_PASSWORD') else '<missing>'}")
    ollama_host = os.getenv("OLLAMA_HOST", "").strip()
    if not ollama_host:
        print("[Env] WARNING: OLLAMA_HOST is empty (acceptable for ingestion; required at query time).")
    else:
        print(f"  OLLAMA_HOST={ollama_host}")
    return failures


def _check_lightrag_and_storages() -> list[str]:
    failures: list[str] = []
    try:
        import lightrag
        import nano_vectordb
        from lightrag import LightRAG, QueryParam
        from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage
        from lightrag.kg.json_kv_impl import JsonKVStorage
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage
        from lightrag.kg.neo4j_impl import Neo4JStorage
        from lightrag.utils import EmbeddingFunc

        print(f"[LightRAG] version={getattr(lightrag, '__version__', 'unknown')}")
        print(
            "[LightRAG] Storage classes: "
            f"{Neo4JStorage.__name__}, {NanoVectorDBStorage.__name__}, "
            f"{JsonKVStorage.__name__}, {JsonDocStatusStorage.__name__}"
        )
        print(f"[NanoVectorDB] version={getattr(nano_vectordb, '__version__', 'unknown')}")
        for name, obj in (
            ("LightRAG.__init__", LightRAG.__init__),
            ("LightRAG.ainsert_custom_kg", LightRAG.ainsert_custom_kg),
            ("LightRAG.initialize_storages", LightRAG.initialize_storages),
            ("LightRAG.finalize_storages", LightRAG.finalize_storages),
            ("LightRAG.aquery", LightRAG.aquery),
            ("QueryParam", QueryParam),
            ("EmbeddingFunc", EmbeddingFunc),
        ):
            print(f"  sig {name}{inspect.signature(obj)}")
    except Exception as exc:
        failures.append(f"LightRAG/NanoVectorDB check failed: {type(exc).__name__}: {exc}")
    return failures


def _check_cuda_and_bge() -> list[str]:
    failures: list[str] = []
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer

        cuda_ok = torch.cuda.is_available()
        print(f"[PyTorch] {torch.__version__} | CUDA available={cuda_ok}")
        if cuda_ok:
            free_b, total_b = torch.cuda.mem_get_info()
            print(
                f"[GPU] {torch.cuda.get_device_name(0)} | "
                f"free={free_b / 1e9:.2f} GB / total={total_b / 1e9:.2f} GB"
            )
        else:
            print("[GPU] WARNING: CUDA not available; falling back to CPU.")

        model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        expected_dim = int(os.getenv("EMBEDDING_DIM", "1024"))
        max_seq_len = int(os.getenv("EMBEDDING_MAX_SEQ_LEN", "512"))
        requested_device = os.getenv("EMBEDDING_DEVICE", "cuda")
        device = requested_device if (requested_device != "cuda" or cuda_ok) else "cpu"
        use_fp16 = os.getenv("EMBEDDING_FP16", "true").lower() == "true" and device == "cuda"
        normalize = os.getenv("EMBEDDING_NORMALIZE", "true").lower() == "true"

        model_kwargs = {"torch_dtype": torch.float16} if use_fp16 else {}
        model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        model.max_seq_length = max_seq_len

        with torch.inference_mode():
            vec = model.encode(
                ["AccessError in HR: Access Denied"],
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            ).astype(np.float32)

        norm = float(np.linalg.norm(vec[0]))
        alloc_gb = torch.cuda.memory_allocated() / 1e9 if cuda_ok else 0.0
        print(
            f"[BGE-M3] model={model_name}, device={device}, fp16={use_fp16}, "
            f"shape={vec.shape}, dtype={vec.dtype}, norm={norm:.4f}, "
            f"torch_cuda_alloc={alloc_gb:.2f} GB"
        )
        if vec.shape != (1, expected_dim):
            failures.append(f"Expected embedding shape (1, {expected_dim}), got {vec.shape}")
    except Exception as exc:
        failures.append(f"CUDA/BGE-M3 check failed: {type(exc).__name__}: {exc}")
    return failures


def _check_neo4j() -> list[str]:
    failures: list[str] = []
    try:
        from neo4j import GraphDatabase

        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USERNAME", "neo4j")
        pwd = os.getenv("NEO4J_PASSWORD", "")
        db = os.getenv("NEO4J_DATABASE", "neo4j")

        driver = GraphDatabase.driver(uri, auth=(user, pwd), connection_timeout=5.0)
        try:
            driver.verify_connectivity()
            with driver.session(database=db) as session:
                row = session.run("RETURN 1 AS ok, count {()} AS node_count").single()
                print(f"[Neo4j] Connected to {uri} (db={db}): {dict(row)}")
        finally:
            driver.close()
    except Exception as exc:
        failures.append(f"Neo4j connectivity failed: {type(exc).__name__}: {exc}")
    return failures


def _check_datasets_and_column_map() -> list[str]:
    failures: list[str] = []
    try:
        import pandas as pd
        import psutil
        import yaml

        vm = psutil.virtual_memory()
        print(f"[System] RAM available={vm.available / 1e9:.2f} GB / total={vm.total / 1e9:.2f} GB")

        dataset_dir = Path(os.getenv("DATASET_DIR", "./dataset"))
        if not dataset_dir.is_absolute():
            dataset_dir = (PROJECT_ROOT / dataset_dir).resolve()

        csv_files = {
            "testcases": dataset_dir / "structured" / "testcases.csv",
            "test_execution": dataset_dir / "structured" / "test_execution.csv",
            "defects": dataset_dir / "structured" / "defects.csv",
        }
        for key, path in csv_files.items():
            if not path.exists():
                failures.append(f"Missing CSV for {key}: {path}")
            else:
                print(f"[Dataset] Found {key}: {path.relative_to(PROJECT_ROOT)}")

        logs_dir = dataset_dir / "unstructured" / "failure_logs"
        log_files = sorted(logs_dir.glob("logs_*.txt")) if logs_dir.exists() else []
        print(f"[Dataset] Found {len(log_files)} failure log files in {logs_dir.relative_to(PROJECT_ROOT)}")
        if len(log_files) != 10:
            failures.append(f"Expected 10 failure log files, found {len(log_files)}")

        if not COLUMN_MAP_PATH.exists():
            failures.append(f"Missing column map: {COLUMN_MAP_PATH}")
            return failures

        col_map = yaml.safe_load(COLUMN_MAP_PATH.read_text(encoding="utf-8"))
        for section, path in csv_files.items():
            if not path.exists():
                continue
            headers = set(pd.read_csv(path, nrows=0).columns)
            section_map = col_map.get(section, {})
            bad_cols = [
                f"{logical}->{actual}"
                for logical, actual in section_map.items()
                if actual is not None and actual not in headers
            ]
            if bad_cols:
                failures.append(f"Invalid column_map entries for {section}: {bad_cols}")
            else:
                print(f"[ColumnMap] {section}: {len(section_map)} logical fields verified against CSV headers")
    except Exception as exc:
        failures.append(f"Dataset/column_map check failed: {type(exc).__name__}: {exc}")
    return failures


def main() -> int:
    print("=== PRISM Environment Check ===")
    failures: list[str] = []
    failures.extend(_check_python_and_env())
    failures.extend(_check_lightrag_and_storages())
    failures.extend(_check_cuda_and_bge())
    failures.extend(_check_neo4j())
    failures.extend(_check_datasets_and_column_map())

    if failures:
        print("\n=== FAILED ===")
        for item in failures:
            print(f"ERROR: {item}")
        return 1

    print("\n=== ALL ENVIRONMENT CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
