"""Plan, checkpoint and verify native LightRAG insertion of the frozen SRS."""

from __future__ import annotations

import gc
import hashlib
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import (
    compute_mdhash_id,
    make_relation_chunk_key,
    make_relation_vdb_ids,
    normalize_entity_name,
    sanitize_text_for_encoding,
)
from lightrag.utils_pipeline import normalize_document_file_path
from neo4j import READ_ACCESS, GraphDatabase

from src.knowledge_graph.kg_builder import to_lightrag_custom_kg
from src.rag.indexer import IndexerConfig, _encode_sync, _file_sha256, _save_manifest, create_lightrag_instance


ROOT = Path(__file__).resolve().parents[2]
KEYS = ("entities", "relationships", "chunks")
VECTOR_ID_RE = re.compile(rb'"__id__"\s*:\s*"((?:ent|rel|chunk)-[0-9a-f]{32})"')


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _pair(row: dict) -> tuple[str, str]:
    return tuple(sorted((row["src_id"], row["tgt_id"])))


def _chunk_id(row: dict) -> str:
    return compute_mdhash_id(sanitize_text_for_encoding(row["content"]), prefix="chunk-")


def _vector_ids(payload: dict[str, list[dict]]) -> dict[str, set[str]]:
    return {
        "entities": {compute_mdhash_id(r["entity_name"], prefix="ent-") for r in payload["entities"]},
        "relationships": {make_relation_vdb_ids(*_pair(r))[0] for r in payload["relationships"]},
        "chunks": {_chunk_id(r) for r in payload["chunks"]},
    }


def _persisted_vector_ids(path: Path) -> set[str]:
    """Read persisted NanoVectorDB row identities without loading its matrix twice."""
    ids = set()
    count = 0
    carry = b""
    with path.open("rb") as stream:
        header = stream.read(512)
        _require(bool(re.search(rb'"embedding_dim"\s*:\s*1024\b', header)), f"Unexpected embedding dimension in {path}")
        stream.seek(0)
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            blob = carry + part
            for match in VECTOR_ID_RE.finditer(blob):
                if match.end() < len(carry):
                    continue
                count += 1
                ids.add(match[1].decode("ascii"))
            carry = blob[-100:]
    _require(len(ids) == count, f"Duplicate vector IDs in {path}")
    return ids


def _plan_batches(
    rows: dict[str, list[dict]], core_names: set[str], batch_size: int,
) -> list[dict[str, list[dict]]]:
    """Add each chunk once and send one explicit citation per object in each native call."""
    _require(batch_size > 0, "Insertion batch size must be positive")
    chunks = {r["source_id"]: r for r in rows["chunks"]}
    attached: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"entities": [], "relationships": []})
    requirements = set()
    for key in ("entities", "relationships"):
        for row in rows[key]:
            _require(bool(row["source_ids"]), f"SRS {key} record has no evidence")
            for source in row["source_ids"]:
                _require(source in chunks, f"Unresolved SRS source {source}")
                attached[source][key].append({**row, "source_id": source})
            if key == "entities" and row["entity_type"] == "Requirement":
                requirements.update(row["source_ids"])

    trace = {sid for sid in chunks if sid.split(":", 1)[1].split(":", 1)[0] == "30.1"}
    batches = []
    existing = set(core_names)
    for phase in (chunks.keys() - requirements - trace, requirements, trace):
        pending = sorted(phase)
        while pending:
            selected, remaining = [], []
            names: set[str] = set()
            pairs: set[tuple[str, str]] = set()
            for sid in pending:
                bundle = attached[sid]
                node_names = {r["entity_name"] for r in bundle["entities"]}
                edge_pairs = {_pair(r) for r in bundle["relationships"]}
                if len(selected) >= batch_size or names & node_names or pairs & edge_pairs:
                    remaining.append(sid)
                    continue
                selected.append(sid)
                names.update(node_names)
                pairs.update(edge_pairs)
            _require(bool(selected), "SRS evidence bundling cannot advance")
            existing.update(names)
            _require(all(set(pair) <= existing for pair in pairs), "Native batch would create an endpoint placeholder")
            batches.append(to_lightrag_custom_kg(
                [r for sid in selected for r in attached[sid]["entities"]],
                [r for sid in selected for r in attached[sid]["relationships"]],
                [chunks[sid] for sid in selected],
            ))
            pending = remaining
    return batches


def _live_graph(cfg: IndexerConfig, srs_names: set[str]) -> dict:
    _require(bool(re.fullmatch(r"[A-Za-z0-9_]+", cfg.workspace)), "Invalid workspace label")
    label = f"`{cfg.workspace}`"
    desc_hash = hashlib.sha256()
    srs_nodes = {}
    core_types = Counter()
    modules = {}
    with GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password), connection_timeout=10) as driver:
        with driver.session(database=cfg.neo4j_database, default_access_mode=READ_ACCESS) as session:
            for row in session.run(f"MATCH (n:{label}) RETURN properties(n) AS node ORDER BY n.entity_id"):
                node = row["node"]
                name = node["entity_id"]
                if name in srs_names:
                    _require(name not in srs_nodes, f"Duplicate live SRS entity {name}")
                    srs_nodes[name] = node
                else:
                    core_types[node["entity_type"]] += 1
                    desc_hash.update(f"{name}\t{node.get('description') or ''}\n".encode())
                    if node["entity_type"] == "Module":
                        modules[name] = node
            counts = session.run(
                f"MATCH (a:{label})-[r]->(b:{label}) "
                "RETURN count(r) AS total, count(CASE WHEN a.entity_id IN $srs OR b.entity_id IN $srs THEN 1 END) AS srs",
                srs=sorted(srs_names),
            ).single(strict=True)
            relationships = {
                tuple(sorted((record["src"], record["tgt"]))): record["edge"]
                for record in session.run(
                    f"MATCH (a:{label})-[r]->(b:{label}) "
                    "WHERE a.entity_id IN $srs OR b.entity_id IN $srs "
                    "RETURN a.entity_id AS src, b.entity_id AS tgt, properties(r) AS edge",
                    srs=sorted(srs_names),
                )
            }
    _require(counts["srs"] == len(relationships), "Duplicate live SRS relationship pairs")
    return {
        "core_types": dict(core_types), "core_relationships": counts["total"] - counts["srs"],
        "core_descriptions_sha256": desc_hash.hexdigest(), "modules": modules,
        "nodes": srs_nodes, "relationships": relationships,
    }


def _core_catalog(processed: Path) -> tuple[set[str], dict[str, set[str]], dict, dict]:
    names = set()
    vectors = {key: set() for key in KEYS}
    relationship_types = Counter()
    chunk_kinds = Counter()
    for row in _read_jsonl(processed / "entities.jsonl"):
        name = normalize_entity_name(row["entity_name"])
        names.add(name)
        vectors["entities"].add(compute_mdhash_id(name, prefix="ent-"))
    for row in _read_jsonl(processed / "relationships.jsonl"):
        vectors["relationships"].add(make_relation_vdb_ids(*map(normalize_entity_name, _pair(row)))[0])
        relationship_types.update(r["rel_type"] for r in row["logical_relations"])
    for row in _read_jsonl(processed / "chunks.jsonl"):
        vectors["chunks"].add(_chunk_id(row))
        chunk_kinds[row["record_kind"]] += 1
    return names, vectors, dict(relationship_types), dict(chunk_kinds)


def _verify_disk(
    workspace: Path, expected: dict[str, set[str]], active: dict[str, dict], evidence_ids: set[str],
) -> dict[str, int]:
    for kind, ids in expected.items():
        observed = _persisted_vector_ids(workspace / f"vdb_{kind}.json")
        _require(observed == ids, f"{kind} vector identities differ: {len(ids-observed)} missing, {len(observed-ids)} extra")
    evidence = json.loads((workspace / "kv_store_text_chunks.json").read_bytes())
    _require(evidence.keys() == expected["chunks"], "KV text and chunk vectors disagree")
    for key, row in active.items():
        stored = evidence[key]
        _require(stored["source_id"] == row["source_id"] and
                 stored["content"] == sanitize_text_for_encoding(row["content"]) and
                 stored["file_path"] == normalize_document_file_path(row["file_path"]),
                 f"Persisted evidence differs for {key}")
    _require(evidence_ids <= evidence.keys(), "Missing referenced evidence in persisted KV storage")
    return {kind: len(ids) for kind, ids in expected.items()}


async def _verify_batch(rag, payload: dict[str, list[dict]]) -> None:
    aliases = {r["source_id"]: _chunk_id(r) for r in payload["chunks"]}
    for kind, ids in _vector_ids(payload).items():
        store = getattr(rag, f"{kind}_vdb")
        vectors = await store.get_vectors_by_ids(sorted(ids))
        _require(set(vectors) == ids, f"Native {kind} vectors missing after flush")
        for val in vectors.values():
            arr = np.asarray(val)
            _require(arr.shape == (1024,) and bool(np.isfinite(arr).all()) and
                     bool(np.isclose(np.linalg.norm(arr), 1.0, atol=1e-3)), f"Invalid persisted {kind} vector")
    for row in payload["chunks"]:
        stored = await rag.text_chunks.get_by_id(aliases[row["source_id"]])
        _require(stored is not None and stored["source_id"] == row["source_id"], "Native chunk alias did not persist")
    for row in payload["entities"]:
        value = await rag.chunk_entity_relation_graph.get_node(row["entity_name"])
        refs = await rag.entity_chunks.get_by_id(row["entity_name"])
        _require(value is not None and value["description"] == row["description"] and
                 value["entity_type"] == row["entity_type"] and refs is not None and
                 aliases[row["source_id"]] in refs["chunk_ids"], f"Entity verification failed for {row['entity_name']}")
    pairs = [_pair(row) for row in payload["relationships"]]
    edges = await rag.chunk_entity_relation_graph.get_edges_batch([{"src": a, "tgt": b} for a, b in pairs])
    tracked = await rag.relation_chunks.get_by_ids([make_relation_chunk_key(*pair) for pair in pairs])
    for row, pair, refs in zip(payload["relationships"], pairs, tracked, strict=True):
        edge = edges.get(pair) or edges.get(pair[::-1])
        _require(edge is not None and edge["description"] == row["description"] and
                 edge["keywords"] == row["keywords"] and float(edge["weight"]) == float(row["weight"]) and
                 refs is not None and aliases[row["source_id"]] in refs["chunk_ids"],
                 f"Relationship verification failed for {pair}")


async def _write_pending_batches(cfg, path, manifest, batch_keys, payloads, completed) -> None:
    checkpoints = manifest["batches"]
    rag = create_lightrag_instance(cfg, allow_llm=False)
    await rag.initialize_storages()
    try:
        await initialize_pipeline_status(workspace=cfg.workspace)
        for name, payload in zip(batch_keys[len(completed):], payloads[len(completed):], strict=True):
            checkpoint = {"status": "in_progress", "counts": {key: len(value) for key, value in payload.items()}}
            checkpoints[name] = checkpoint
            _save_manifest(path, manifest)
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            try:
                await rag.ainsert_custom_kg(payload)
                await _verify_batch(rag, payload)
            except BaseException as exc:
                checkpoint.update(status="failed", error=f"{type(exc).__name__}: {exc}", partial_writes_possible=True)
                _save_manifest(path, manifest)
                raise
            checkpoint.update(
                status="completed", seconds=round(time.perf_counter() - start, 2),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(), rss_bytes=psutil.Process().memory_info().rss,
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
            _save_manifest(path, manifest)
            print(name, checkpoint, flush=True)
    finally:
        await rag.finalize_storages()


def _check_files(processed: Path, manifest: dict, core_snapshot: dict) -> None:
    hashes = {processed / name: sha for name, sha in manifest["artifact_sha256"].items()}
    hashes.update({ROOT / "config" / name: sha for name, sha in manifest["config_sha256"].items()})
    hashes.update({processed / name: r["sha256"] for name, r in core_snapshot["processed_files"].items() if r["is_core"]})
    for path, expected in hashes.items():
        _require(_file_sha256(path) == expected, f"Frozen input hash mismatch: {path}")


async def run_srs_ingestion(cfg: IndexerConfig, *, dry_run: bool) -> int:
    processed = cfg.processed_dir
    path = processed / "srs_ingestion_manifest.json"
    manifest = json.loads(path.read_bytes())
    _require(manifest["status"] in {"not_inserted", "inserted"}, "SRS insertion manifest has an unknown state")
    snapshot = json.loads((processed / "baseline_snapshot.json").read_bytes())
    _require(cfg.workspace == snapshot["workspace"], "The target is not the approved main workspace")
    _check_files(processed, manifest, snapshot)
    _require(not manifest["validation"]["errors"] and not manifest["validation"]["object_supernodes"], "Frozen SRS validation failed")
    _require((cfg.embedding_model, cfg.embedding_dim, cfg.embedding_max_seq_len, cfg.embedding_normalize) ==
             ("BAAI/bge-m3", 1024, 512, True), "Embedding settings do not match the approved model")
    _require(cfg.embedding_device == "cuda" and cfg.embedding_fp16 and torch.cuda.is_available(), "Configured CUDA/FP16 unavailable")
    rows = {key: list(_read_jsonl(processed / f"srs_{key}.jsonl")) for key in KEYS}
    _require({key: len(value) for key, value in rows.items()} == manifest["counts"], "Frozen SRS counts differ")
    _require(all(0 < c["token_count"] <= 512 for c in rows["chunks"]), "Invalid SRS chunk size")
    core_names, core_ids, core_types, core_chunk_kinds = _core_catalog(processed)
    core_manifest = json.loads((processed / "ingestion_manifest.json").read_bytes())
    _require(core_manifest["workspace"] == cfg.workspace and
             all(b["status"] == "completed" for b in core_manifest["batches"].values()),
             "Core insertion is not fully checkpointed")
    _require({key: len(ids) for key, ids in core_ids.items()} == core_manifest["totals"], "Core canonical counts differ")
    srs_names = {r["entity_name"] for r in rows["entities"]}
    canonical_core = {n.casefold() for n in core_names}
    _require(len(srs_names) == len(rows["entities"]) and
             len({n.casefold() for n in srs_names}) == len(srs_names) and
             all(normalize_entity_name(n) == n and n.casefold() not in canonical_core for n in srs_names),
             "SRS entity collision or name normalization change")
    endpoints = {n for r in rows["relationships"] for n in (r["src_id"], r["tgt_id"])}
    shared = endpoints - srs_names
    _require(shared <= core_names and all(n.startswith("Module ") for n in shared), "Unknown or unapproved shared endpoint")
    _require(len({_pair(r) for r in rows["relationships"]}) == len(rows["relationships"]), "Duplicate SRS relationship pair")
    _require(all(not set(make_relation_vdb_ids(*_pair(r))) & core_ids["relationships"]
                 for r in rows["relationships"]), "Native relationship ID would overwrite or delete a core vector")
    srs_vectors = _vector_ids(rows)
    _require(all(len(srs_vectors[key]) == len(rows[key]) and not (srs_vectors[key] & core_ids[key]) for key in KEYS),
             "SRS vector identity or sanitized chunk-content collision")
    payloads = _plan_batches(rows, core_names, cfg.ingestion_batch_size)
    batch_keys = [f"batch_{i:04d}" for i in range(1, len(payloads) + 1)]
    payload_hash = _digest(payloads)
    checkpoints = manifest["batches"]
    _require(not checkpoints or manifest.get("payload_sha256") == payload_hash, "Resume payload does not match the checkpoint")
    completed = [name for name, item in checkpoints.items() if item["status"] == "completed"]
    _require(completed == batch_keys[:len(checkpoints)], "A prior batch needs reconciliation before resume")
    prior_payloads = payloads[:len(completed)]
    expected_ids = {
        key: core_ids[key] | set().union(*(_vector_ids(payload)[key] for payload in prior_payloads))
        for key in KEYS
    }
    live = _live_graph(cfg, srs_names)
    base = snapshot["neo4j"]
    _require(live["core_types"] == base["counts_by_type"] and live["core_relationships"] == base["relationships"] and
             live["core_descriptions_sha256"] == base["descriptions_sha256"], "Live core graph differs from its baseline")
    _require(set(live["nodes"]) == {r["entity_name"] for p in prior_payloads for r in p["entities"]} and
             set(live["relationships"]) == {_pair(r) for p in prior_payloads for r in p["relationships"]},
             "Live SRS graph does not match its checkpoint")
    _require(shared <= live["modules"].keys(), "Shared Module does not exist in the main workspace")
    baseline_modules = manifest.get("core_modules", live["modules"])
    _require(shared <= baseline_modules.keys(), "Missing preserved Module properties")
    workspace = cfg.working_dir / cfg.workspace
    tracking_before = json.loads((workspace / "kv_store_entity_chunks.json").read_bytes())
    module_tracking = manifest.get("core_module_tracking")
    if module_tracking is None:
        module_tracking = {name: tracking_before[name]["chunk_ids"] for name in shared}
    for name in shared:
        _require(set(module_tracking[name]) <= set(tracking_before[name]["chunk_ids"]),
                 f"Existing Module tracking differs from its baseline: {name}")
    del tracking_before
    prior_chunks = {_chunk_id(c): c for p in prior_payloads for c in p["chunks"]}
    disk = _verify_disk(workspace, expected_ids, prior_chunks, set(prior_chunks))
    plan = {
        "workspace": cfg.workspace, "payload_sha256": payload_hash,
        "core_counts": core_manifest["totals"], "srs_counts": manifest["counts"],
        "shared_module_count": len(shared), "combined_unique_entities": len(core_names | srs_names),
        "core_logical_relationship_types": core_types,
        "srs_logical_relationship_types": manifest["validation"]["expected_relationship_counts"],
        "core_chunks_by_source": core_chunk_kinds, "srs_chunks_by_source": {"srs_document": len(rows["chunks"])},
        "already_persisted_vectors": disk, "remaining_batches": len(payloads) - len(completed),
        "pending_unique_records": {key: len(srs_vectors[key] - expected_ids[key]) for key in KEYS},
        "total_batches": len(payloads),
        "projected_vectors": {key: len(core_ids[key] | srs_vectors[key]) for key in KEYS},
        "incremental_raw_float32_bytes": sum(map(len, srs_vectors.values())) * 1024 * 4,
        "validation": "passed",
    }
    print(json.dumps(plan, indent=2), flush=True)
    if dry_run or manifest["status"] == "inserted":
        return 0

    if len(completed) < len(payloads):
        result = _encode_sync(["Requirement FR-COM-008", "BusinessObject Payment"], cfg)
        _require(result.shape == (2, 1024) and bool(np.isfinite(result).all()) and
                 bool(np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=1e-3)), "BGE-M3 readiness check failed")
    if not completed:
        dumps = list(ROOT.glob("neo4j*.dump"))
        _require(any(dump.stat().st_size > 0 for dump in dumps), "No existing Neo4j dump for the main workspace")
        candidates = sorted((ROOT / "backups").glob(f"{cfg.workspace}_*"))
        storage_files = sorted(p for p in workspace.iterdir() if p.is_file() and p.suffix == ".json")
        live_hashes = {file.name: _file_sha256(file) for file in storage_files}
        backup = next((candidate for candidate in candidates if all(
            (candidate / name).exists() and _file_sha256(candidate / name) == sha for name, sha in live_hashes.items()
        )), None)
        if backup is None:
            backup = ROOT / "backups" / f"{cfg.workspace}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            backup.mkdir(parents=True)
            for live_file in storage_files:
                dest = backup / live_file.name
                shutil.copy2(live_file, dest)
                _require(_file_sha256(dest) == live_hashes[live_file.name], f"Workspace backup failed for {live_file.name}")
        manifest["storage_backup"] = str(backup)
    manifest.update(payload_sha256=payload_hash, core_modules=baseline_modules, core_module_tracking=module_tracking,
                    workspace=cfg.workspace)
    if len(completed) < len(payloads):
        _save_manifest(path, manifest)
        await _write_pending_batches(cfg, path, manifest, batch_keys, payloads, completed)
        gc.collect()

    final = _live_graph(cfg, srs_names)
    _require(final["core_descriptions_sha256"] == base["descriptions_sha256"] and
             final["core_types"] == base["counts_by_type"] and final["core_relationships"] == base["relationships"],
             "Core Neo4j data changed during SRS insertion")
    _require(final["nodes"].keys() == srs_names and final["relationships"].keys() ==
             {_pair(r) for r in rows["relationships"]}, "Persisted SRS graph differs from the frozen graph")
    aliases = {r["source_id"]: _chunk_id(r) for r in rows["chunks"]}
    entity_tracking = json.loads((workspace / "kv_store_entity_chunks.json").read_bytes())
    edge_tracking = json.loads((workspace / "kv_store_relation_chunks.json").read_bytes())
    for row in rows["entities"]:
        name = row["entity_name"]
        node = final["nodes"][name]
        _require(node["description"] == row["description"] and node["entity_type"] == row["entity_type"] and
                 node["file_path"] == normalize_document_file_path(row["file_path"]) and
                 {aliases[s] for s in row["source_ids"]} <= set(entity_tracking[name]["chunk_ids"]),
                 f"Entity content or evidence differs for {name}")
    for row in rows["relationships"]:
        pair = _pair(row)
        edge = final["relationships"][pair]
        _require(edge["description"] == row["description"] and edge["keywords"] == row["keywords"] and
                 edge["file_path"] == normalize_document_file_path(row["file_path"]) and
                 {aliases[s] for s in row["source_ids"]} <= set(edge_tracking[make_relation_chunk_key(*pair)]["chunk_ids"]),
                 f"Relationship content or evidence differs for {pair}")
    for module in shared:
        original, current = baseline_modules[module], final["modules"][module]
        _require(all(current.get(key) == value for key, value in original.items() if key != "source_id") and
                 set(original["source_id"].split(GRAPH_FIELD_SEP)) <= set(current["source_id"].split(GRAPH_FIELD_SEP)) and
                 set(module_tracking[module]) <= set(entity_tracking[module]["chunk_ids"]),
                 f"Existing Module properties or provenance changed for {module}")
    evidence_ids = set()
    for tracking in (entity_tracking, edge_tracking):
        for row in tracking.values():
            evidence_ids.update(row["chunk_ids"])
    final_vectors = _verify_disk(
        workspace, {key: core_ids[key] | srs_vectors[key] for key in KEYS},
        {aliases[r["source_id"]]: r for r in rows["chunks"]},
        evidence_ids,
    )
    _check_files(processed, manifest, snapshot)
    manifest["verification"] = {
        "neo4j_nodes": sum(final["core_types"].values()) + len(final["nodes"]),
        "neo4j_relationships": final["core_relationships"] + len(final["relationships"]),
        "vectors": final_vectors, "kv_chunks": final_vectors["chunks"],
        "core_descriptions_sha256": final["core_descriptions_sha256"],
        "logical_relationship_types": dict(Counter(core_types) + Counter(plan["srs_logical_relationship_types"])),
    }
    manifest["status"] = "inserted"
    _save_manifest(path, manifest)
    print(json.dumps(manifest["verification"], indent=2), flush=True)
    return 0
