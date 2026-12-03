"""Run the complete PRISM gold set and resume from durable question checkpoints."""

import asyncio
import csv
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.endpoint import OllamaEndpoint, OllamaSettings, OllamaUnavailableError
from src.rag.identifier_extractor import extract_entity_names
from src.rag.indexer import IndexerConfig, OcrSettings
from src.rag.query import QuerySettings, open_application


WORKBOOK = ROOT / "gold_set_100.xlsx"
OUTPUT = ROOT / "evaluation" / "results" / "eval_100"
LOG = logging.getLogger("prism.eval")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
ABSTAIN = re.compile(r"\b(?:insufficient evidence|no (?:relevant |available )?(?:evidence|information|records?)|"
                     r"(?:not enough|no reliable) (?:evidence|information|data)|"
                     r"(?:cannot|can't|unable to) (?:determine|answer|verify|find|confirm)|"
                     r"(?:is |was )?not (?:provided|available|documented|recorded|found|specified))\b", re.I)
NUMBER = r"(?<![\w.-])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.-])"
COUNTS = {"defect_count", "testcase_count", "total_count"}
TEXT_FIELDS = {"root_cause", "exception_message"}


def now():
    return datetime.now(timezone.utc).isoformat()


def workbook_rows(path, extra_columns=()):
    """Read the supplied single-sheet OOXML workbook without installing packages."""
    with ZipFile(path) as book:
        def xml(name):
            return ET.fromstring(book.read(name))

        def text(node):
            return "".join(part.text or "" for part in node.iter(NS + "t"))

        strings = ([text(node) for node in xml("xl/sharedStrings.xml")]
                   if "xl/sharedStrings.xml" in book.namelist() else [])
        table = []
        for row in xml("xl/worksheets/sheet1.xml").iter(NS + "row"):
            cells = {}
            for cell in row:
                if cell.tag != NS + "c":
                    continue
                column = re.match(r"[A-Z]+", cell.attrib["r"])[0]
                value = cell.findtext(NS + "v")
                kind = cell.get("t")
                cells[column] = (strings[int(value)] if kind == "s" else
                                 text(cell) if kind == "inlineStr" else value)
            if any(value is not None for value in cells.values()):
                table.append(cells)
    header, *data = table
    columns = ("id", "query_type", "difficulty", "question", "gold_answer", "expected_ids",
               "expected_intent", "gold_nodes", "gold_facts", "answerable", "tie_at_cutoff", *extra_columns)
    indexes = {title: col for col, title in header.items() if title in columns}
    rows = [{name: cells.get(indexes[name]) for name in columns} for cells in data]
    if (len(rows) != 100 or len({row['id'] for row in rows}) != 100
            or any(not row["id"] or not row["question"] for row in rows)):
        raise ValueError("Expected 100 unique question IDs with question text.")
    for row in rows:
        for field, default in (("expected_ids", "{}"), ("gold_nodes", "[]"), ("gold_facts", "[]")):
            row[field] = json.loads(row[field] or default)
        if row["answerable"] not in {"0", "1"}:
            raise ValueError(f"Invalid answerability label for {row['id']}.")
        row["answerable"] = row["answerable"] == "1"
    return rows


class QueryTelemetry(logging.Handler):
    """Capture the existing structured per-query log without changing retrieval."""

    latest = None

    def emit(self, record):
        if record.name == "prism.query":
            self.latest = json.loads(record.getMessage())


def canonical_ids(values):
    return {name.split(" ", 1)[1] for value in values for name in extract_entity_names(str(value))}


def contains(text, value):
    literal = re.escape(" ".join(str(value).casefold().split()))
    return bool(re.search(rf"(?<!\w){literal}(?!\w)", " ".join(text.casefold().split())))


def numerical_fact(answer, fact, single):
    """Require counts to appear by their group label or in an explicit count statement."""
    label = str(fact.get("entity", ""))
    wanted = Decimal(str(fact["value"]))
    clean = re.sub(r"\[\d+\]|[*`_]", "", answer.split("### References", 1)[0], flags=re.I)
    if single and re.fullmatch(rf"\s*{NUMBER}\s*\.?\s*", clean):
        return Decimal(clean.strip().rstrip(".").replace(",", "")) == wanted
    candidates = set()
    for line in re.split(r"\n|(?<=[.!?;])\s+", clean):
        if not single:
            label_pattern = rf"(?<!\w){re.escape(label)}(?!\w)"
            expressions = (rf"{label_pattern}\s*(?:[:|=–—-]\s*|\s+)(?P<n>{NUMBER})",
                           rf"(?P<n>{NUMBER})\s*(?:defects?\s+)?(?:for|in|under)\s+{label_pattern}")
        else:
            expressions = (rf"(?P<n>{NUMBER})\s+(?:distinct\s+)?(?:defects?|test[ _]?cases?|bugs?|records?|matches|results)",
                           rf"\b(?:count|total|found|returned|there (?:are|is|were)|verified by)\s*(?:[:=|]\s*)?(?P<n>{NUMBER})")
        for expression in expressions:
            for match in re.finditer(expression, line, re.I):
                candidates.add(Decimal(match["n"].replace(",", "")))
    return candidates == {wanted}


def score(row, result):
    graph = result["retrieval"]
    expected = canonical_ids([*row["gold_nodes"], *(identifier for group in row["expected_ids"].values()
                                                  for identifier in group)])
    names = [entity.get("entity_name", "") for entity in graph.get("entities", [])]
    names.extend(chunk.get("content", "") for chunk in graph.get("chunks", []))
    names.extend(graph.get("aggregation", {}).get("matches", []))
    retrieved = canonical_ids(names)
    metrics = {key: None for key in ("correctness", "gold_fact_coverage", "entity_precision", "entity_recall",
                                     "entity_f1", "numerical_accuracy", "aggregation_accuracy", "intent_accuracy",
                                     "unanswerable_accuracy")}
    if result["error"]:
        return metrics, sorted(expected), sorted(retrieved), [], row["answerable"]
    answer = result["generated_answer"].split("### References", 1)[0]
    if expected:
        matches = len(retrieved & expected)
        metrics.update(entity_precision=matches / len(retrieved) if retrieved else 0.0,
                       entity_recall=matches / len(expected), entity_f1=2 * matches / (len(expected) + len(retrieved)))
    predicted = result["predicted_intent"]
    # These labels are the only direct equivalences between the two taxonomies.
    mapped = {"semantic lookup": "semantic_search", "similarity": "semantic_search"}.get(predicted)
    if mapped:
        metrics["intent_accuracy"] = int(mapped == row["expected_intent"])
    abstained = result["insufficient_evidence"] or bool(ABSTAIN.search(answer))
    if not row["answerable"]:
        metrics["unanswerable_accuracy"] = metrics["correctness"] = int(abstained)
        return metrics, sorted(expected), sorted(retrieved), [], False
    facts = row["gold_facts"]
    count_facts = [fact for fact in facts if fact["field"] in COUNTS and type(fact["value"]) in {int, float}]
    coverage, numeric, outcomes = [], [], []
    for fact in facts:
        value, field = fact["value"], fact["field"]
        if fact in count_facts:
            matched = numerical_fact(answer, fact, len(count_facts) == 1)
            numeric.append(matched)
        elif value is None or field in TEXT_FIELDS:
            matched = None
        elif isinstance(value, list):
            matched = sum(contains(answer, item) for item in value) / len(value) if value else None
        else:
            matched = contains(answer, value)
        if matched is not None:
            coverage.append(matched)
        outcomes.append({**fact, "deterministic_match": matched})
    if coverage:
        metrics["gold_fact_coverage"] = statistics.mean(coverage)
    if numeric:
        metrics["numerical_accuracy"] = statistics.mean(numeric)
        if row["query_type"] == "aggregation":
            metrics["aggregation_accuracy"] = int(all(numeric)) if not row["tie_at_cutoff"] else None
    exact_output = result["retrieval"].get("aggregation")
    if (exact_output and exact_output["kind"] == "count" and len(facts) == len(count_facts) == 1
            and not row["tie_at_cutoff"]):
        metrics["correctness"] = int(exact_output["count"] == count_facts[0]["value"])
    elif result["insufficient_evidence"]:
        metrics["correctness"] = 0
    pending = metrics["correctness"] is None
    return metrics, sorted(expected), sorted(retrieved), outcomes, pending


def prediction(row, outcome, telemetry, attempts, elapsed, fingerprint):
    plan = telemetry.get("plan", {})
    result = {
        "id": row["id"], "query_type": row["query_type"], "difficulty": row["difficulty"],
        "question": row["question"], "gold_answer": row["gold_answer"], "answerable": row["answerable"],
        "expected_ids": row["expected_ids"], "gold_nodes": row["gold_nodes"],
        "expected_intent": row["expected_intent"], "predicted_intent": plan.get("intent"),
        "strategy": outcome.route, "planned_strategy": plan.get("strategy"), "plan": plan,
        "planned_depth": plan.get("max_depth"), "actual_depth": telemetry.get("actual_depth"),
        "generated_answer": outcome.text, "retrieval": outcome.data, "counts": outcome.counts,
        "source_references": outcome.data.get("references", []), "graph_paths": telemetry.get("paths", []),
        "workspace": outcome.workspace, "native_mode": outcome.actual_mode,
        "screenshot_fallback": outcome.fallback_reason is not None, "fallback_reason": outcome.fallback_reason,
        "stage_seconds": telemetry.get("seconds_by_stage", {}), "query_seconds": outcome.seconds,
        "total_seconds": elapsed, "attempts": attempts, "error": outcome.error,
        "insufficient_evidence": outcome.insufficient, "completed_at": now(), "workbook_sha256": fingerprint,
    }
    deterministic, expected, retrieved, facts, pending = score(row, result)
    return dict(result, expected_entities=expected, retrieved_entities=retrieved, gold_fact_results=facts,
                metrics=deterministic, semantic_judgment_pending=pending and not outcome.error)


def checkpoint(path, rows, fingerprint):
    if not path.exists():
        path.touch()
        return {}
    valid_ids = {row["id"]: row["question"] for row in rows}
    records = {}
    with path.open("rb+") as file:
        while line := file.readline():
            offset = file.tell()
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n") or file.read(1):
                    raise ValueError("Invalid complete checkpoint line.")
                file.truncate(offset - len(line))
                break
            key = record["id"]
            if key in records or record["workbook_sha256"] != fingerprint or valid_ids.get(key) != record["question"]:
                raise ValueError("Checkpoint ID, question, or workbook fingerprint conflicts with this gold set.")
            records[key] = record
            if not line.endswith(b"\n"):
                file.write(b"\n")
                break
    return records


def metrics_for(records):
    times = sorted(row["total_seconds"] for row in records)
    eligible = [row for row in records if not row["error"]]
    values = {}
    for key in ("correctness", "gold_fact_coverage", "entity_precision", "entity_recall", "entity_f1",
                "numerical_accuracy", "aggregation_accuracy", "intent_accuracy", "unanswerable_accuracy"):
        samples = [row["metrics"][key] for row in records if row["metrics"][key] is not None]
        values[key] = {"value": statistics.mean(samples) if samples else None, "n": len(samples)}
    return {"completed": len(records), "successful": len(eligible),
            "successful_query_rate": len(eligible) / len(records) if records else None,
            "semantic_judgments_pending": sum(bool(row["semantic_judgment_pending"]) for row in records),
            "insufficient_evidence": sum(row["insufficient_evidence"] for row in records),
            "screenshot_fallbacks": sum(row["screenshot_fallback"] for row in records),
            "strategies": dict(Counter(row["strategy"] for row in records)),
            "latency_seconds": {"mean": statistics.mean(times) if times else None,
                                "median": statistics.median(times) if times else None,
                                "p95": times[math.ceil(0.95 * len(times)) - 1] if times else None},
            "deterministic_metrics": values}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def write_csv(path, records, columns):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow({key: json_text(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    tmp.replace(path)


def export(rows, records, summary):
    ordered = [records[row["id"]] for row in rows if row["id"] in records]
    gold = {row["id"]: row for row in rows}
    by_type = {kind: metrics_for([r for r in ordered if r["query_type"] == kind])
               for kind in sorted({row["query_type"] for row in rows})}
    summary.update(metrics=metrics_for(ordered), per_query_type=by_type, updated_at=now(), total_questions=len(rows))
    detail_fields = ("id query_type difficulty question gold_answer generated_answer answerable expected_ids gold_nodes "
                     "expected_entities retrieved_entities expected_intent predicted_intent strategy planned_strategy "
                     "planned_depth actual_depth native_mode workspace counts retrieval source_references graph_paths "
                     "screenshot_fallback fallback_reason stage_seconds query_seconds total_seconds attempts error "
                     "insufficient_evidence gold_fact_results metrics semantic_judgment_pending completed_at").split()
    write_csv(OUTPUT / "detailed_results.csv", ordered, detail_fields)
    metric_names = list(next(iter(by_type.values()))["deterministic_metrics"])
    flat_types = []
    for kind, details in by_type.items():
        values = {"query_type": kind, **details, **details["latency_seconds"]}
        for name, measure in details["deterministic_metrics"].items():
            values.update({name: measure["value"], f"{name}_n": measure["n"]})
        flat_types.append(values)
    write_csv(OUTPUT / "per_type_metrics.csv", flat_types,
              "query_type completed successful successful_query_rate semantic_judgments_pending insufficient_evidence "
              "screenshot_fallbacks strategies mean median p95".split() +
              [key for name in metric_names for key in (name, f"{name}_n")])
    judge_tmp = OUTPUT / "judge_inputs.tmp"
    with judge_tmp.open("w", encoding="utf-8") as file:
        for row in ordered:
            if row["semantic_judgment_pending"]:
                keys = ("id", "query_type", "difficulty", "question", "gold_answer", "generated_answer",
                        "expected_entities", "gold_nodes", "source_references", "retrieval", "gold_fact_results")
                file.write(json_text({**{key: row[key] for key in keys}, "gold_facts": gold[row["id"]]["gold_facts"]}) + "\n")
    judge_tmp.replace(OUTPUT / "judge_inputs.jsonl")
    tmp = OUTPUT / "summary_metrics.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT / "summary_metrics.json")


async def reachable(endpoint):
    for attempt in range(1, 4):
        try:
            if endpoint.settings.model not in await endpoint.list_models():
                LOG.error("Remote endpoint reachable but the configured model is unavailable.")
                return False
            return True
        except OllamaUnavailableError:
            LOG.warning("Ollama readiness attempt %d/3 failed.", attempt)
            if attempt < 3:
                await asyncio.sleep(2 ** attempt)
    return False


async def evaluate(rows, records, summary, llm):
    # Health probes are short. Query calls retain the application's configured provider timeout.
    from dataclasses import replace

    endpoint = OllamaEndpoint(replace(llm, max_retries=1, timeout_seconds=min(10, llm.timeout_seconds)))
    if not await reachable(endpoint):
        summary["status"] = "endpoint_unavailable"
        return 2
    capture = QueryTelemetry()
    logger = logging.getLogger("prism.query")
    logger.addHandler(capture)
    start = perf_counter()
    initial = len(records)
    try:
        async with open_application() as (app, _, _), asyncio.timeout(None):
            with (OUTPUT / "predictions.jsonl").open("a", encoding="utf-8", newline="\n") as file:
                for row in rows:
                    if row["id"] in records:
                        continue
                    began = perf_counter()
                    for attempt in range(1, 4):
                        capture.latest = None
                        outcome = await app.ask(row["question"])
                        if outcome.error != "OllamaUnavailableError":
                            break
                        LOG.warning("%s endpoint failure, attempt %d/3.", row["id"], attempt)
                        if attempt < 3:
                            await asyncio.sleep(2 ** attempt)
                    if outcome.error == "OllamaUnavailableError" and not await reachable(endpoint):
                        summary.update(status="endpoint_unavailable", interrupted_question_id=row["id"],
                                       interrupted_attempts=attempt, interruption_error=outcome.error)
                        return 2
                    record = prediction(row, outcome, capture.latest or {}, attempt, perf_counter() - began,
                                        summary["workbook_sha256"])
                    file.write(json_text(record) + "\n")
                    file.flush()
                    os.fsync(file.fileno())
                    records[row["id"]] = record
                    done = len(records)
                    elapsed = perf_counter() - start
                    eta = elapsed / (done - initial) * (len(rows) - done)
                    LOG.info("%d/%d %s %s elapsed %.1fs ETA %.1fs", done, len(rows), row["id"],
                             outcome.error or "completed", elapsed, eta)
    finally:
        logger.removeHandler(capture)
    summary["status"] = "complete"
    return 0


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(OUTPUT / "evaluation.log", encoding="utf-8")])
    for name in ("lightrag", "neo4j", "httpx", "httpcore", "nano-vectordb"):
        logging.getLogger(name).setLevel(logging.WARNING)
    rows = workbook_rows(WORKBOOK)
    fingerprint = hashlib.sha256(WORKBOOK.read_bytes()).hexdigest()
    records = checkpoint(OUTPUT / "predictions.jsonl", rows, fingerprint)
    cfg, ocr, llm = IndexerConfig.from_env(), OcrSettings.from_env(), OllamaSettings.from_env()
    from dataclasses import asdict

    summary = {
        "started_at": now(), "status": "starting", "workbook": WORKBOOK.name, "workbook_sha256": fingerprint,
        "resumed_questions": len(records), "configuration": {
            "query": asdict(QuerySettings.from_env(cfg, llm)), "primary_workspace": cfg.workspace,
            "screenshot_workspace": ocr.ocr_workspace, "neo4j_database": cfg.neo4j_database,
            "vector_storage": "NanoVectorDBStorage", "embedding_model": cfg.embedding_model,
            "embedding_dim": cfg.embedding_dim, "embedding_device_configured": cfg.embedding_device,
            "embedding_normalized": cfg.embedding_normalize, "embedding_fp16": cfg.embedding_fp16,
            "embedding_batch_size": cfg.embedding_batch_size, "embedding_max_seq_length": cfg.embedding_max_seq_len,
            "ollama_model": llm.model, "ollama_host_configured": bool(llm.host), "ollama_num_ctx": llm.num_ctx,
            "ollama_temperature": llm.temperature, "ollama_seed": llm.seed,
            "ollama_timeout_seconds": llm.timeout_seconds, "ollama_provider_retries": llm.max_retries,
            "evaluation_query_attempts": 3,
        }, "scoring_notes": {
            "metrics": "Per-metric n is the number scored. Errors are excluded from quality metrics and included in success rate.",
            "correctness": "Deterministic subset only. Open-ended correctness is pending offline judgment.",
            "fact_coverage": "Literal structured value and ID checks and group-bound counts. Free-text causes and messages require semantic judgment.",
            "entities": "Macro scores over questions with expected canonical IDs, using retrieved graph entities, chunks and exact lists. Legacy LOG/SRS/screenshot labels without canonical graph IDs are excluded.",
            "intent": "Limited mapped agreement because workbook labels and planner intents differ. Only similarity and semantic lookup map to semantic_search.",
            "numerical": "Exact count extraction with label or count context. Aggregation accuracy requires all scored counts, excluding cutoff ties. Ranking quality is pending judgment.",
            "latency": "Total includes retries and backoff. Per-stage timing is from the final pipeline attempt. P95 uses nearest rank.",
            "unanswerable": "Explicit refusal or pipeline insufficient-evidence signal, on labeled unanswerable questions.",
        },
    }
    LOG.info("Complete gold-set evaluation, %d/100 already checkpointed.", len(records))
    code = 0
    try:
        if len(records) == len(rows):
            summary["status"] = "complete"
        else:
            code = asyncio.run(evaluate(rows, records, summary, llm))
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        code = 130
    except Exception as exc:
        summary.update(status="run_error", error=type(exc).__name__)
        LOG.error("Evaluation stopped with %s.", type(exc).__name__)
        code = 1
    finally:
        summary["finished_at"] = now()
        export(rows, records, summary)
        LOG.info("Status %s. %d/100 checkpointed. Outputs: %s", summary["status"], len(records), OUTPUT)
    return code


if __name__ == "__main__":
    sys.exit(main())
