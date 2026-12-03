"""Evaluate PRISM retrieval over all workbook rows without answer generation."""

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil
import torch
from neo4j import AsyncGraphDatabase

from run_eval import WORKBOOK, QueryTelemetry, canonical_ids, contains, json_text, now, workbook_rows, write_csv
from src.knowledge_graph.ontology import ALLOWED_RELATIONSHIPS
from src.llm.endpoint import OllamaEndpoint, OllamaSettings, OllamaUnavailableError, build_lightrag_llm
from src.rag import query, query_planner
from src.rag.graph_retriever import GraphRetriever
from src.rag.indexer import IndexerConfig, OcrSettings, create_lightrag_instance


OUTPUT = WORKBOOK.parent / "evaluation" / "results" / "retrieval_100"
PREDICTIONS = OUTPUT / "retrieval_predictions.jsonl"
LOG = logging.getLogger("prism.retrieval_eval")
STAGES = ("deterministic", "semantic", "semantic_filtered", "final")
FIELDS = ("entities", "relationships", "chunks")
INTENTS = {
    "defect_analysis": ("analysis",), "testcase_lookup": ("property lookup", "relationship lookup", "aggregation"),
    "execution_context": ("analysis", "relationship lookup"), "semantic_search": ("semantic lookup", "similarity"),
    "testcase_to_defects": ("relationship lookup", "aggregation"), "defect_to_testcase": ("relationship lookup",),
    "defect_lookup": ("property lookup", "relationship lookup"), "execution_lookup": ("property lookup", "relationship lookup"),
    "unanswerable": (),
}
UNAVAILABLE = (
    "relationship_precision", "relationship_recall", "relationship_f1", "gold_path_completeness",
    "complete_gold_path_success", "expected_traversal_depth", "unnecessary_branch_expansion",
    "chunk_precision", "chunk_recall", "source_accuracy", "relevant_context_ratio", "expected_strategy_accuracy",
    "ranked_result_accuracy", "conflict_handling_accuracy", "adversarial_resistance_accuracy",
    *(f"{metric}@{k}" for k in (1, 3, 5, 10, 20) for metric in ("hit_rate", "precision", "recall", "ndcg")), "mrr",
)
ID_MENTION = re.compile(r"(?<![\w-])(?:BUG|TC|EXEC|REQ|B|NFR|BR|FR-[A-Z]+)[-_ ]\d+(?![\w-])", re.I)
PROPERTY_ALIASES = {"operating_system": "os", "linked_test_case": "linked_test_case", "build_number": "build"}
COUNT_FIELDS = {"total_count", "defect_count", "testcase_count"}


def counts(data):
    return {kind: len(data.get(kind, [])) for kind in FIELDS}


def record_ids(data):
    return canonical_ids([*(r.get("entity_name", "") for r in data.get("entities", [])),
                          *(r.get("content", "") for r in data.get("chunks", [])),
                          *data.get("aggregation", {}).get("matches", [])])


def ratios(expected, retrieved, *, eligible):
    if not expected or not eligible:
        return None
    tp = len(expected & retrieved)
    return {"tp": tp, "retrieved": len(retrieved), "expected": len(expected),
            "precision": tp / len(retrieved) if retrieved else 0.0,
            "recall": tp / len(expected), "f1": 2 * tp / (len(expected) + len(retrieved))}


def path_checks(graph):
    """Verify that each reported path step has a stored, ontology-valid directed edge."""
    types = {e["entity_name"]: e.get("entity_type") for e in graph.get("entities", [])}
    edges = {(r.get("src_id"), r.get("predicate"), r.get("tgt_id")) for r in graph.get("relationships", [])}
    checks = []
    for path in graph.get("paths", []):
        names, relations, directions = (path[key] for key in ("entities", "relationships", "reverse"))
        valid = len(names) == len(relations) + 1 == len(directions) + 1
        for index, (predicate, reverse) in enumerate(zip(relations, directions)):
            pair = names[index:index + 2]
            if len(pair) != 2:
                valid = False
                break
            source, target = reversed(pair) if reverse else pair
            valid &= ((source, predicate, target) in edges and
                      (types.get(source), predicate, types.get(target)) in ALLOWED_RELATIONSHIPS)
        checks.append(bool(valid))
    return checks


def fact_results(row, evidence):
    final = evidence["final"]
    texts = [item.get("content", "") for item in final.get("chunks", [])]
    property_rows = [(entity.get("entity_name", ""), entity.get("properties", {}))
                     for entity in final.get("entities", [])]
    observed_ids = record_ids(final)
    aggregate = final.get("aggregation")
    numeric_facts = [fact for fact in row["gold_facts"] if fact["field"] in COUNT_FIELDS]
    results = []
    for fact in row["gold_facts"]:
        field, value = fact["field"], fact["value"]
        subject = canonical_ids([fact.get("entity", "")])
        relevant = [text for text in texts if not subject or subject & canonical_ids([text])]
        if field in COUNT_FIELDS:
            # Only an actual exact aggregation can substantiate a count. Multiple grouped counts
            # cannot be compared to a single ungrouped payload.
            matched = (aggregate["count"] == value if aggregate and len(numeric_facts) == 1
                       and not row["expected_group_by"] and not row["expected_filters"] and not row["group_filters"] else None)
        elif value is None or field in {"root_cause", "exception_message"}:
            matched = None
        elif isinstance(value, list):
            expected = canonical_ids(value)
            matched = len(observed_ids & expected) / len(expected) if expected else None
        elif canonical_ids([value]):
            keys = canonical_ids([value])
            matched = keys <= observed_ids
        else:
            alias = PROPERTY_ALIASES.get(field, field)
            fields = [values for text in relevant for values in re.findall(
                rf"^(?:{re.escape(field)}|{re.escape(alias)}):[ \t]*([^\r\n]+)", text, re.I | re.M)]
            fields.extend(str(entry["value"]) for name, props in property_rows
                          if not subject or subject & canonical_ids([name]) for entry in props.get(field, []))
            matched = any(contains(text, value) for text in fields)
        results.append({**fact, "deterministic_match": matched})
    return results


def score(row, record):
    evidence, plan = record["evidence"], record["plan"]
    raw_gold = [*row["gold_nodes"], *(item for items in row["expected_ids"].values() for item in items)]
    expected = canonical_ids(raw_gold) if row["answerable"] else set()
    mentions = canonical_ids(ID_MENTION.findall(row["question"]))
    extracted = canonical_ids(record["extracted_identifiers"])
    targets = expected - mentions
    stage_sets = {stage: record_ids(evidence.get(stage, {})) for stage in STAGES}
    final, exact, semantic, filtered = (stage_sets[key] for key in ("final", "deterministic", "semantic", "semantic_filtered"))
    complete = record["status"] == "complete"
    entity_scores = {stage: ratios(expected, stage_sets[stage], eligible=stage in evidence and
                                  (stage != "final" or complete or bool(evidence[stage]))) for stage in STAGES}
    fact_scores = fact_results(row, evidence)
    covered = [item["deterministic_match"] for item in fact_scores if item["deterministic_match"] is not None]
    numeric = [item["deterministic_match"] for item in fact_scores if item["field"] in COUNT_FIELDS
               and item["deterministic_match"] is not None]
    path_valid = path_checks(evidence.get("deterministic", {}))
    supported = record["evidence_sufficient"]
    duplicates = sum(value for stage in ("semantic", "screenshot")
                     for key, value in record["telemetry"].get(f"{stage}_discarded", {}).items() if key.endswith("_duplicate"))
    considered = sum(counts(evidence.get("semantic_filtered", {})).values()) + sum(counts(evidence.get("screenshot_filtered", {})).values())
    filters = {**row["expected_filters"], **row["group_filters"]}
    # Check all predicate values on the same source row, without borrowing matches from unrelated chunks.
    eligible_filter_rows = [chunk for chunk in evidence["final"].get("chunks", []) if
                            re.match(r"Defect BUG-\d+\b", chunk.get("content", ""))]
    filter_matches = 0
    for chunk in eligible_filter_rows:
        fields = dict(re.findall(r"^([a-z_]+):[ \t]*([^\r\n]+)", chunk["content"], re.M))
        filter_matches += all(fields.get(key, "").strip().casefold() in
                              {str(item).casefold() for item in (value if isinstance(value, list) else [value])}
                              for key, value in filters.items())
    anchors = canonical_ids(evidence.get("deterministic", {}).get("anchors", []))
    paths = evidence.get("deterministic", {}).get("paths", [])
    reached = canonical_ids([p["entities"][-1] for p, valid in zip(paths, path_valid) if valid])
    compatible = INTENTS.get(row["expected_intent"], ())
    measures = {
        "seed_recall": len(mentions & final) / len(mentions) if mentions and (complete or final) else None,
        "target_recall": len(targets & final) / len(targets) if targets and (complete or final) else None,
        "target_reachability": len(targets & reached) / len(targets) if targets and paths else None,
        "ontology_path_validity": statistics.mean(path_valid) if path_valid else None,
        "intent_accuracy": int(plan.get("intent") in compatible) if compatible and plan and complete else None,
        "evidence_sufficiency": int(supported) if supported is not None else None,
        "unanswerable_accuracy": int(not supported) if not row["answerable"] and supported is not None else None,
        "false_positive_sufficiency": int(supported) if not row["answerable"] and supported is not None else None,
        "false_negative_sufficiency": int(not supported) if row["answerable"] and supported is not None else None,
        "fact_coverage": statistics.mean(covered) if covered and (complete or final) else None,
        "exact_count_accuracy": statistics.mean(numeric) if numeric else None,
        "exact_aggregation_success": int(bool(evidence["final"].get("aggregation"))) if complete and
        (row["expected_group_by"] or any(item["field"] in COUNT_FIELDS for item in row["gold_facts"])) else None,
        "filtered_record_precision": filter_matches / len(eligible_filter_rows) if filters and eligible_filter_rows else None,
        "duplicate_evidence_ratio": duplicates / considered if considered else None,
        "invalid_id_not_resolved": int(not (mentions & anchors)) if not row["answerable"] and mentions
        and all(int(re.search(r"\d+$", item)[0]) >= 999000 for item in mentions) and "deterministic" in evidence else None,
    }
    fusion = None
    if record["strategy"] == "combined" and expected and "deterministic" in evidence and "semantic" in evidence:
        fusion = {"semantic_additional_gold_ids": len((semantic - exact) & expected),
                  "deterministic_additional_gold_ids": len((exact - semantic) & expected),
                  "gold_ids_removed_filtering": len((semantic - filtered) & expected),
                  "unannotated_ids_removed_filtering": len((semantic - filtered) - expected),
                  "duplicates_removed": duplicates,
                  "recall_gain_over_deterministic": (len(final & expected) - len(exact & expected)) / len(expected),
                  "semantic_payload_tokens": record["stage_payload_tokens"].get("semantic"),
                  "deterministic_payload_tokens": record["stage_payload_tokens"].get("deterministic"),
                  "final_context_tokens": record["context_tokens"]}
    return {"metrics": measures, "entity_metrics": entity_scores, "fact_results": fact_scores, "fusion": fusion,
            "identifier_metrics": ratios(mentions, extracted, eligible=True), "expected_entities": sorted(expected),
            "expected_seed_mentions": sorted(mentions), "retrieved_entities": sorted(final)}


class Observation:
    """Attach process-local probes to existing retrieval entry points."""

    def __init__(self, app):
        self.app = app
        self.reset()

    def reset(self):
        self.evidence, self.timing = {}, {}
        self.remote_calls = Counter({"planning": 0, "keyword_extraction": 0})
        self.context = None
        self.planning = False
        self.identifier_names = []

    def install(self, stack, endpoint_online):
        app = self.app
        execute = app.graph.execute
        planner = app.planner.plan
        extractor = query_planner.extract_entity_names
        combine, relevant = query._combined_context, query._relevant_data
        chat = OllamaEndpoint.chat

        async def observed_plan(question):
            self.planning = True
            try:
                return await planner(question)
            finally:
                self.planning = False

        def observed_identifiers(text):
            start = perf_counter()
            self.identifier_names = extractor(text)
            self.timing["identifier_extraction"] = perf_counter() - start
            return self.identifier_names

        async def observed_graph(plan):
            data = await execute(plan)
            self.evidence["deterministic"] = data
            return data

        async def observed_chat(endpoint, *args, **kwargs):
            stage = "planning" if self.planning else "keyword_extraction"
            if not endpoint_online[0]:
                self.remote_calls[f"{stage}_circuit_skipped"] += 1
                raise OllamaUnavailableError("Remote circuit paused for this evaluation.")
            self.remote_calls[stage] += 1
            return await chat(endpoint, *args, **kwargs)

        def observed_filter(native, plan, graph, discarded):
            result = relevant(native, plan, graph, discarded)
            self.evidence[f"{self.channel}_filtered"] = result
            return result

        def observed_fusion(*args, **kwargs):
            result = combine(*args, **kwargs)
            self.context = result[0]
            return result

        async def blocked_generation(*args, **kwargs):
            raise AssertionError("Retrieval evaluation must never generate an answer.")

        def wrap_native(method, channel):
            async def read(question_text, *, param):
                self.channel = channel
                result = await method(question_text, param=param)
                self.evidence[channel] = result.get("data", {})
                self.evidence[f"{channel}_native_metadata"] = result.get("metadata", {})
                return result
            return read

        for rag, channel in ((app.primary, "semantic"), (app.screenshots, "screenshot")):
            stack.enter_context(patch.object(rag, "aquery_data", wrap_native(rag.aquery_data, channel)))
            stack.enter_context(patch.object(rag, "aquery_llm", blocked_generation))
        stack.enter_context(patch.object(app.graph, "execute", observed_graph))
        stack.enter_context(patch.object(app.planner, "plan", observed_plan))
        stack.enter_context(patch.object(query_planner, "extract_entity_names", observed_identifiers))
        stack.enter_context(patch.object(query, "_relevant_data", observed_filter))
        stack.enter_context(patch.object(query, "_combined_context", observed_fusion))
        stack.enter_context(patch.object(OllamaEndpoint, "chat", observed_chat))


async def endpoint_ready(settings):
    endpoint = OllamaEndpoint(replace(settings, max_retries=1, timeout_seconds=min(settings.timeout_seconds, 8)))
    for attempt in range(3):
        try:
            return settings.model in await endpoint.list_models()
        except OllamaUnavailableError:
            LOG.warning("Ollama readiness check %d/3 failed", attempt + 1)
            if attempt < 2:
                await asyncio.sleep(2 ** (attempt + 1))
    return False


@asynccontextmanager
async def offline_application(cfg, ocr, llm):
    """Open read-only native snapshots for the offline portions of the same pipeline.

    The primary mix query cannot pass keyword extraction with the circuit open.
    Only the primary evidence KV and screenshot naive stores need initialization.
    No file-backed configuration namespace is claimed and no snapshot is flushed.
    """
    settings = query.QuerySettings.from_env(cfg, llm)
    binding = build_lightrag_llm(llm, use_cache=False, max_tokens=settings.max_answer_tokens)

    class NoWrites:
        global_config = {"enable_llm_cache": False}

        async def index_done_callback(self):
            return None

    primary, screenshots = [create_lightrag_instance(cfg, workspace_override=workspace, llm_binding=binding,
                                                     enable_llm_cache=False)
                            for workspace in (cfg.workspace, ocr.ocr_workspace)]
    for rag in (primary, screenshots):
        await rag.text_chunks.initialize()
        no_writes = NoWrites()
        rag.llm_response_cache = no_writes
        rag.text_chunks.index_done_callback = no_writes.index_done_callback
    await screenshots.chunks_vdb.initialize()
    async with AsyncGraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password)) as driver:
        await driver.verify_connectivity()
        graph = GraphRetriever(driver, cfg.neo4j_database, primary.text_chunks, depth=settings.graph_depth)
        yield query.QueryApplication(primary, screenshots, settings, graph,
                                     query_planner.QueryPlanner(settings.graph_depth, binding[0]))


def checkpoint(rows, fingerprint):
    known = {row["id"]: row["question"] for row in rows}
    PREDICTIONS.touch(exist_ok=True)
    records = {}
    with PREDICTIONS.open("rb+") as file:
        while line := file.readline():
            end = file.tell()
            try:
                record = json.loads(line)
            except ValueError:
                if line.endswith(b"\n"):
                    raise
                file.truncate(end - len(line))
                break
            if record["workbook_sha256"] != fingerprint or known.get(record["id"]) != record["question"]:
                raise ValueError("Checkpoint does not match the workbook.")
            records[record["id"]] = record
            if not line.endswith(b"\n"):
                file.write(b"\n")
    return records


async def collect_sources(app, evidence):
    sources = {}
    for rag, stages in ((app.primary, ("deterministic", "semantic", "semantic_filtered")),
                        (app.screenshots, ("screenshot", "screenshot_filtered"))):
        ids = list(dict.fromkeys(chunk["chunk_id"] for stage in stages
                                 for chunk in evidence.get(stage, {}).get("chunks", []) if chunk.get("chunk_id")))
        if ids:
            original = await rag.text_chunks.get_by_ids(ids)
            sources[rag.workspace] = {key: value for key, value in zip(ids, original) if value}
    return sources


async def evaluate(rows, records, summary, cfg, ocr, llm):
    online = [await endpoint_ready(llm)]
    summary["endpoint_initially_available"] = online[0]
    if not online[0]:
        LOG.warning("Remote calls paused after readiness retries. Continuing the retrieval-only pass; dependent rows will be marked deferred.")
    cold = perf_counter()
    async with AsyncExitStack() as stack:
        if online[0]:
            app, _, _ = await stack.enter_async_context(query.open_application())
        else:
            app = await stack.enter_async_context(offline_application(cfg, ocr, llm))
        summary["storage_initialization_seconds"] = perf_counter() - cold
        summary["storage_open_mode"] = "normal" if online[0] else "read_only_offline_snapshots"
        summary["embedding_model_load"] = "lazy; first embedding call includes model initialization"
        capture = QueryTelemetry()
        logger = logging.getLogger("prism.query")
        logger.addHandler(capture)
        stack.callback(logger.removeHandler, capture)
        observer = Observation(app)
        observer.install(stack, online)
        start = perf_counter()
        processed = 0
        tasks = [row for row in rows if row["id"] not in records or
                 (records[row["id"]]["status"] == "deferred" and online[0])]
        process = psutil.Process()
        with PREDICTIONS.open("a", encoding="utf-8", newline="\n") as file:
            for row in tasks:
                began = perf_counter()
                attempts = []
                for attempt in range(1, 4):
                    capture.latest = None
                    observer.reset()
                    outcome = await app.ask(row["question"], view="data")
                    meta = capture.latest or {}
                    plan = meta.get("plan", {})
                    remote_failure = (outcome.error == "OllamaUnavailableError" or meta.get("semantic_available") is False
                                      or plan.get("planning_fallback") == "OllamaUnavailableError")
                    attempts.append({"seconds": outcome.seconds, "error": outcome.error,
                                     "remote_failure": remote_failure, "llm_calls": dict(observer.remote_calls)})
                    if not remote_failure or not online[0] or attempt == 3:
                        break
                    await asyncio.sleep(2 ** attempt)
                if remote_failure and online[0] and not await endpoint_ready(llm):
                    online[0] = False
                    LOG.warning("Endpoint circuit opened. Later LLM-dependent rows will be deferred.")
                status = "deferred" if remote_failure else "failed" if outcome.error else "complete"
                evidence = {**observer.evidence, "final": outcome.data}
                for name in ("semantic", "screenshot"):
                    if name in evidence and f"{name}_filtered" not in evidence:
                        evidence[f"{name}_filtered"] = evidence[name]
                warnings = []
                try:
                    sources = await collect_sources(app, evidence)
                except Exception as exc:
                    warnings.append(f"Source hydration failed: {type(exc).__name__}")
                    sources = {}
                if remote_failure:
                    warnings.append("Remote-dependent retrieval or planning incomplete; evidence may be partial.")
                if plan.get("planning_fallback"):
                    warnings.append(f"Planner fallback: {plan['planning_fallback']}")
                if observer.context is not None:
                    context_tokens = len(app.primary.tokenizer.encode(observer.context))
                    token_method = "exact_fused_context"
                else:
                    context_tokens = None
                    token_method = None
                payload_tokens = {stage: len(app.primary.tokenizer.encode(json_text(evidence[stage])))
                                  for stage in STAGES if stage in evidence and evidence[stage]}
                record = {
                    "id": row["id"], "question": row["question"], "query_type": row["query_type"],
                    "difficulty": row["difficulty"], "answerable": row["answerable"], "expected_intent": row["expected_intent"],
                    "gold_nodes": row["gold_nodes"], "gold_facts": row["gold_facts"], "expected_ids": row["expected_ids"],
                    "expected_filters": row["expected_filters"], "group_filters": row["group_filters"],
                    "expected_group_by": row["expected_group_by"], "tie_at_cutoff": row["tie_at_cutoff"],
                    "extracted_identifiers": observer.identifier_names, "plan": plan, "predicted_intent": plan.get("intent"),
                    "strategy": outcome.route, "planned_depth": plan.get("max_depth"), "actual_depth": meta.get("actual_depth"),
                    "paths": meta.get("paths", []), "evidence": evidence, "source_records": sources,
                    "source_references": outcome.data.get("references", []), "workspace": outcome.workspace,
                    "screenshot_fallback": bool(outcome.fallback_reason), "fallback_reason": outcome.fallback_reason,
                    "evidence_sufficient": not outcome.insufficient if status == "complete" else None,
                    "insufficient_evidence": outcome.insufficient, "raw_pipeline_error": outcome.error,
                    "status": status, "warnings": warnings, "telemetry": meta,
                    "attempts": attempts, "counts": outcome.counts, "context_tokens": context_tokens,
                    "context_token_method": token_method, "stage_payload_tokens": payload_tokens,
                    "stage_seconds": {**meta.get("seconds_by_stage", {}), **observer.timing}, "query_seconds": outcome.seconds,
                    "total_seconds": perf_counter() - began, "rss_bytes": process.memory_info().rss,
                    "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                    "completed_at": now(), "workbook_sha256": summary["workbook_sha256"],
                }
                record.update(score(row, record))
                file.write(json_text(record) + "\n")
                file.flush()
                os.fsync(file.fileno())
                records[row["id"]] = record
                processed += 1
                elapsed = perf_counter() - start
                eta = elapsed / processed * (len(tasks) - processed)
                LOG.info("%d/100 saved %s %s | run %d/%d | elapsed %.1fs ETA %.1fs",
                         len(records), row["id"], status, processed, len(tasks), elapsed, eta)
    summary["status"] = "remote_deferred" if any(r["status"] == "deferred" for r in records.values()) else "complete"


def distribution(values):
    data = sorted(values)
    n = len(data)
    return {"n": n, "mean": statistics.mean(data) if n else None, "median": statistics.median(data) if n else None,
            "stddev": statistics.pstdev(data) if n else None, "p95": data[math.ceil(0.95 * n) - 1] if n else None,
            "max": data[-1] if n else None}


def mean_metric(values, total):
    applicable = [value for value in values if value is not None]
    return {"value": statistics.mean(applicable) if applicable else None, "n": len(applicable),
            "coverage": len(applicable) / total if total else None}


def entity_summary(items, total):
    valid = [value for value in items if value]
    tp, retrieved, expected = (sum(item[key] for item in valid) for key in ("tp", "retrieved", "expected"))
    return {"macro": {key: mean_metric([item[key] for item in valid], total) for key in ("precision", "recall", "f1")},
            "micro": {"precision": tp / retrieved if retrieved else (0.0 if expected else None),
                      "recall": tp / expected if expected else None,
                      "f1": 2 * tp / (retrieved + expected) if retrieved + expected else None,
                      "tp": tp, "retrieved": retrieved, "expected": expected, "n": len(valid),
                      "coverage": len(valid) / total if total else None}}


def summarize(records, total):
    statuses = Counter(r["status"] for r in records)
    metrics = {key: mean_metric([r["metrics"].get(key) for r in records], total)
               for key in set(UNAVAILABLE) | {k for r in records for k in r["metrics"]}}
    for key, check in {
        "planning_fallback_rate": lambda p: bool(p.get("planning_fallback")),
        "planning_validation_failure_rate": lambda p: p.get("planning_fallback") == "ValueError",
        "llm_planning_frequency": lambda p: p.get("method") == "LLM",
        "rule_planning_frequency": lambda p: p.get("method") == "rule-based",
    }.items():
        metrics[key] = mean_metric([int(check(r["plan"])) for r in records if r["plan"]], total)
    metrics["context_tokens"] = mean_metric([r["context_tokens"] for r in records], total)
    return {"total": total, "saved": len(records), "status_counts": dict(statuses),
            "strategy_distribution": dict(Counter(r["strategy"] for r in records)),
            "actual_depth_distribution": dict(Counter(str(r["actual_depth"]) for r in records)),
            "planning_method_distribution": dict(Counter(r["plan"].get("method", "unavailable") for r in records)),
            "entities": {stage: entity_summary([r["entity_metrics"].get(stage) for r in records], total) for stage in STAGES},
            "identifiers": entity_summary([r["identifier_metrics"] for r in records], total), "metrics": metrics,
            "latency": distribution(r["query_seconds"] for r in records),
            "latency_complete": distribution(r["query_seconds"] for r in records if r["status"] == "complete")}


def export(rows, records, summary):
    ordered = [records[row["id"]] for row in rows if row["id"] in records]
    groups = {key: defaultdict(list) for key in ("query_type", "strategy", "difficulty", "actual_depth")}
    for row in ordered:
        for key, group in groups.items():
            group[str(row[key])].append(row)
    detail_fields = ("id question query_type difficulty answerable expected_intent predicted_intent strategy status "
                     "planned_depth actual_depth extracted_identifiers expected_entities retrieved_entities "
                     "source_references screenshot_fallback evidence_sufficient context_tokens counts metrics entity_metrics "
                     "identifier_metrics stage_seconds query_seconds total_seconds raw_pipeline_error warnings").split()
    write_csv(OUTPUT / "detailed_results.csv", ordered, detail_fields)
    summary["overall"] = summarize(ordered, len(rows))
    summary["groups"] = {}
    for key, filename in (("query_type", "per_type_metrics.csv"), ("strategy", "per_route_metrics.csv"),
                          ("difficulty", "per_difficulty_metrics.csv"), ("actual_depth", None)):
        totals = Counter(str(row[key]) for row in rows) if key in {"query_type", "difficulty"} else {}
        bucket = {label: summarize(groups[key].get(label, []), totals.get(label, len(groups[key].get(label, []))))
                  for label in sorted(set(totals) | set(groups[key]))}
        summary["groups"][key] = bucket
        if filename:
            columns = [key, "total", "saved", "status_counts", "entities", "identifiers", "latency", "latency_complete", "metrics"]
            write_csv(OUTPUT / filename, [{key: label, **metrics} for label, metrics in bucket.items()], columns)
    fusion_rows = [{"id": r["id"], "intent": r["predicted_intent"], "query_type": r["query_type"],
                    **(r["fusion"] or {}), "stages": r["entity_metrics"]} for r in ordered if r["strategy"] == "combined"]
    fusion_names = ("semantic_additional_gold_ids deterministic_additional_gold_ids gold_ids_removed_filtering "
                    "unannotated_ids_removed_filtering duplicates_removed recall_gain_over_deterministic semantic_payload_tokens "
                    "deterministic_payload_tokens final_context_tokens").split()
    write_csv(OUTPUT / "fusion_metrics.csv", fusion_rows, ["id", "intent", "query_type", *fusion_names, "stages"])
    summary["fusion"] = {name: mean_metric([r.get(name) for r in fusion_rows], len(fusion_rows)) for name in fusion_names}
    confusion = Counter((r["expected_intent"], r["predicted_intent"], r["status"]) for r in ordered)
    write_csv(OUTPUT / "intent_confusion_matrix.csv", [dict(expected_intent=k[0], predicted_intent=k[1], status=k[2], n=n)
                                                       for k, n in sorted(confusion.items(), key=lambda item: str(item[0]))],
              ["expected_intent", "predicted_intent", "status", "n"])
    latency = []
    all_groups = {"overall": {"all": ordered}, **groups}
    for category, bucket in all_groups.items():
        for label, items in bucket.items():
            names = {key for item in items for key in item["stage_seconds"]} | {"identifier_resolution", "total_retrieval"}
            for name in sorted(names):
                values = [item["query_seconds"] if name == "total_retrieval" else item["stage_seconds"].get(name) for item in items]
                measures = distribution(value for value in values if value is not None)
                latency.append({"group": category, "value": label, "stage": name, "coverage": measures["n"] / len(items) if items else None,
                                **measures})
    write_csv(OUTPUT / "latency_metrics.csv", latency,
              "group value stage coverage n mean median stddev p95 max".split())
    for filename, selected in (("failed_queries.jsonl", [r for r in ordered if r["status"] != "complete"]),
                               ("retrieval_judge_inputs.jsonl", [r for r in ordered if any(r["evidence"].get(k)
                                                                                          for k in ("final", "deterministic", "semantic"))])):
        tmp = (OUTPUT / filename).with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as file:
            for row in selected:
                fields = ("id", "question", "query_type", "status", "raw_pipeline_error", "warnings", "plan", "attempts")
                if filename.startswith("retrieval_judge"):
                    fields += ("gold_nodes", "gold_facts", "expected_filters", "group_filters", "expected_group_by",
                               "tie_at_cutoff", "answerable", "evidence", "source_records", "fact_results")
                file.write(json_text({key: row[key] for key in fields}) + "\n")
        tmp.replace(OUTPUT / filename)
    summary["remote_llm_calls"] = dict(sum((Counter(a["llm_calls"]) for r in ordered for a in r["attempts"]), Counter()))
    summary["peak_sampled_rss_bytes"] = max((r["rss_bytes"] for r in ordered), default=None)
    summary["peak_torch_gpu_allocated_bytes"] = max((r["gpu_peak_allocated_bytes"] for r in ordered
                                                    if r["gpu_peak_allocated_bytes"] is not None), default=None)
    tmp = OUTPUT / "summary_metrics.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT / "summary_metrics.json")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(OUTPUT / "evaluation.log", encoding="utf-8")])
    for name in ("lightrag", "neo4j", "httpx", "httpcore", "prism.query"):
        logging.getLogger(name).setLevel(logging.INFO if name == "prism.query" else logging.WARNING)
    logging.getLogger("prism.query").propagate = False
    rows = workbook_rows(WORKBOOK, ("expected_filters", "group_filters", "expected_group_by"))
    for row in rows:
        for key in ("expected_filters", "group_filters", "tie_at_cutoff"):
            row[key] = json.loads(row[key]) if row[key] else ([] if key == "tie_at_cutoff" else {})
    fingerprint = hashlib.sha256(WORKBOOK.read_bytes()).hexdigest()
    records = checkpoint(rows, fingerprint)
    cfg, ocr, llm = IndexerConfig.from_env(), OcrSettings.from_env(), OllamaSettings.from_env()
    summary = {"started_at": now(), "status": "starting", "workbook_sha256": fingerprint, "questions": len(rows),
               "resumed_rows": len(records), "configuration": {"query": asdict(query.QuerySettings.from_env(cfg, llm)),
                   "primary_workspace": cfg.workspace, "ocr_workspace": ocr.ocr_workspace, "neo4j_database": cfg.neo4j_database,
                   "ollama_model": llm.model, "ollama_num_ctx": llm.num_ctx, "embedding_model": cfg.embedding_model,
                   "embedding_device": cfg.embedding_device, "embedding_fp16": cfg.embedding_fp16,
                   "embedding_normalize": cfg.embedding_normalize, "embedding_dim": cfg.embedding_dim,
                   "embedding_max_seq_len": cfg.embedding_max_seq_len, "embedding_batch_size": cfg.embedding_batch_size,
                   "final_generation": False, "max_attempts_per_query": 3},
               "metric_notes": {
                   "intent_mapping": INTENTS, "intent_mapping_scope": "Broad compatibility, not exact label equivalence. Unanswerable is not a planner intent.",
                   "gold": "No verified current-schema relationship, path, depth, route, source file, chunk IDs, or complete ranked relevance labels. Legacy gold Cypher was neither read nor executed.",
                   "ranking": "Native mix returns budgeted composite evidence without a comparable entity ranking. Exact graph records are unordered for relevance. No ranking scores were invented.",
                   "identifiers": "Mention annotation is independent literal surface extraction over supported canonical IDs. Entity metrics use canonical IDs in evidence and do not include legacy LOG or OCR aliases. Gold entity lists can be samples.",
                   "partial": "Offline evidence is preserved and observed entity scores can be scored for evidence actually returned. Deferred rows are excluded from final sufficiency and intent accuracy. Deferred IDs are retried when remote service recovers.",
                   "facts": "Literal structured coverage only. Sample ID overlap is coverage, not exact completeness. Counts need an untruncated comparable aggregation. Grouped, ranked, tied and free-text evidence is exported for offline judgment.",
                   "filtering": "Filter coverage is measured on defect source rows, not on combinations of values from different chunks. Removed IDs outside gold are unannotated, not proven irrelevant.",
                   "unanswerable": "Sufficiency is the pipeline's signal; false-positive and false-negative rates require a completed route. Conflicts and adversarial resistance need offline review.",
                   "tokens": "Exact context length available for fused context. Serialized stage payload token counts are a separate diagnostic. Native-only aquery_data does not expose its rendered context.",
                   "latency": "Storage initialization separate. Extraction timed independently; DB identifier lookup is included in graph retrieval and not isolated. LLM callback counts exclude health probes and internal provider retry attempts.",
               }}
    LOG.info("Full retrieval pass starting with %d/100 checkpointed rows.", len(records))
    try:
        asyncio.run(evaluate(rows, records, summary, cfg, ocr, llm))
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
    except Exception as error:
        summary.update(status="run_error", run_error=type(error).__name__)
        LOG.error("Run stopped with %s", type(error).__name__)
    finally:
        summary["finished_at"] = now()
        export(rows, records, summary)
        LOG.info("%s | %d/100 rows | %s", summary["status"], len(records), OUTPUT)
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
