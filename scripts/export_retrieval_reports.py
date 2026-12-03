"""Export retrieval-only checkpoints and gold references to CSV and Excel."""

import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean

import xlsxwriter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evaluation/results/retrieval_100"
REPORTS = OUTPUT / "reports"


def load(path):
    return json.loads(path.read_bytes())


def reference_index(rows):
    wanted = {key.upper() for row in rows for key in gold_ids(row)}
    index = defaultdict(list)

    def add(identifier, reason, workspace, chunk_id, chunk):
        key = identifier.upper()
        if key in wanted:
            index[key].append((reason, workspace, chunk_id, chunk))

    for workspace in ("prism_qa", "prism_qa_ocr"):
        path = ROOT / "rag_storage" / workspace / "kv_store_text_chunks.json"
        for chunk_id, chunk in load(path).items():
            source = chunk.get("source_id") or ""
            content = chunk.get("content") or ""
            head = content.partition("\n")[0]
            add(chunk_id, "exact_chunk_id", workspace, chunk_id, chunk)
            add(source, "exact_source_id", workspace, chunk_id, chunk)
            if source.startswith(("defects:", "testcases:", "test_execution:")):
                add(source.partition(":")[2], "primary_record_id", workspace, chunk_id, chunk)
            if source.startswith("logs_"):
                match = re.search(r"\bexecution (EXEC-\d+)\b", head, re.I)
                if match:
                    add("LOG-" + match[1], "failure_log_declared_execution", workspace, chunk_id, chunk)
            if source.startswith("testcases:"):
                match = re.search(r"^requirement_id:[ \t]*(REQ-\d+)[ \t]*$", content, re.M | re.I)
                if match:
                    add(match[1], "test_case_requirement_field", workspace, chunk_id, chunk)
            if source.startswith("srs_"):
                match = re.search(r"\b((?:FR-[A-Z]+|BR|NFR)-\d+)\b", head)
                if match:
                    add(match[1], "srs_requirement_heading", workspace, chunk_id, chunk)
    return index


def gold_ids(row):
    return list(dict.fromkeys(str(value) for value in [*row["gold_nodes"], *(
        item for values in row["expected_ids"].values() for item in values)]))


def primary_metrics(rows, summary):
    lookup = defaultdict(list)
    for row in rows:
        lookup[row["query_type"]].append(row)
    groups = [("ALL", summary["overall"], rows)] + [
        (label, values, lookup[label]) for label, values in sorted(summary["groups"]["query_type"].items())]
    for label, stats, cohort in groups:
        total = stats["total"]

        def metric(name, value, n, note, unit="fraction"):
            return ("overall" if label == "ALL" else "query_type", label, name,
                    "N/A" if value is None else value, unit, n, total, n / total if total else None, note)

        for key, name in (("recall", "Entity Recall"), ("precision", "Annotated Entity Precision"), ("f1", "Annotated Entity F1")):
            entity = stats["entities"]["final"]
            for mode in ("macro", "micro"):
                value = entity[mode][key]
                yield metric(f"{name} ({mode})", value["value"] if mode == "macro" else value,
                             value["n"] if mode == "macro" else entity[mode]["n"],
                             "Observed final evidence, including partial rows; gold IDs may be a sample.")
        for key, name, note in [
            ("mrr", "MRR", "No comparable ranked entity annotations and result order."),
            *((f"hit_rate@{k}", f"Hit Rate@{k}", "No comparable ranked entity annotations and result order.")
              for k in (1, 3, 5, 10, 20)),
            ("fact_coverage", "Gold Fact Coverage", "Deterministically scorable facts in available retrieval evidence."),
            ("exact_count_accuracy", "Aggregation Accuracy", "Comparable unsampled exact counts only; no inferred counts."),
            ("intent_accuracy", "Intent Accuracy", "Workbook-to-planner mapping on comparable completed queries."),
        ]:
            value = stats["metrics"].get(key, {})
            yield metric(name, value.get("value"), value.get("n", 0), note)
        sufficiency = [int(row["answerable"] == row["evidence_sufficient"]) for row in cohort
                       if row["status"] == "complete" and row["evidence_sufficient"] is not None]
        yield metric("Evidence Sufficiency Accuracy", mean(sufficiency) if sufficiency else None, len(sufficiency),
                     "Pipeline sufficiency compared with workbook answerability; deferred queries excluded.")
        for latency, description in (("latency_complete", "completed"), ("latency", "all attempted")):
            distribution = stats[latency]
            for field in ("mean", "median", "p95"):
                yield metric(f"Retrieval Latency {field.upper()} ({description})", distribution[field], distribution["n"],
                             "Retrieval only; excludes initialization and generation.", unit="seconds")


def create_sheet(book, name, headers, widths):
    sheet = book.add_worksheet(name)
    sheet.write_row(0, 0, headers, book.add_format({"bold": True, "bg_color": "#DCE9F4"}))
    sheet.freeze_panes(1, 1)
    for i, width in enumerate(widths):
        sheet.set_column(i, i, width)
    return sheet


def main():
    rows_by_id = {}
    with (OUTPUT / "retrieval_predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            rows_by_id[row["id"]] = row
    rows = list(rows_by_id.values())
    summary = load(OUTPUT / "summary_metrics.json")
    if len(rows) != summary["overall"]["saved"]:
        raise ValueError("Run the retrieval exporter after the evaluation has checkpointed its summary.")
    REPORTS.mkdir(exist_ok=True)
    shutil.copyfile(OUTPUT / "detailed_results.csv", REPORTS / "detailed_results.csv")
    headers = ("group", "query_type", "metric", "value", "unit", "applicable_questions", "total_questions", "coverage", "notes")
    metrics = list(primary_metrics(rows, summary))
    for filename, values in (("consolidated_retrieval_metrics.csv", metrics),
                             ("per_type_metrics.csv", [row for row in metrics if row[0] == "query_type"])):
        with (REPORTS / filename).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(values)

    index = reference_index(rows)
    with xlsxwriter.Workbook(str(REPORTS / "retrieval_evaluation.xlsx"), {
        "strings_to_formulas": False, "strings_to_urls": False,
    }) as book:
        notes = create_sheet(book, "Read Me", ("Item", "Meaning"), (28, 115))
        notes.write_row(1, 0, ("Scope", "Retrieval only. No generated answers. Rows marked deferred are incomplete."))
        notes.write_row(2, 0, ("Gold reference chunks", "The gold workbook labels IDs and facts, not chunk IDs. Reference chunks are exact ID, source, or field matches in the existing stores."))
        notes.write_row(3, 0, ("Actual retrieved chunks", "Full chunk text when captured in the source store. Evidence is separated by retrieval stage."))
        notes.write_row(4, 0, ("Text part", "Long chunk text is stored in successive numbered cells/rows to avoid Excel truncation."))
        queries = create_sheet(book, "Queries and Routes", (
            "Question ID", "Question", "Query type", "Difficulty", "Status", "Planned route", "Actual route", "Native mode",
            "Intent", "Planning method", "Planned depth", "Actual depth", "Gold IDs", "Retrieved IDs", "Gold facts",
            "Final chunks", "Reference chunks", "Screenshot fallback", "Sufficiency", "Retrieval seconds",
        ), (15, 85, 25, 14, 14, 18, 17, 13, 24, 16, 13, 13, 48, 48, 85, 13, 16, 15, 14, 18))
        reference = create_sheet(book, "Gold Reference Chunks", (
            "Question ID", "Gold ID", "Match method", "Workspace", "Chunk ID", "Source ID", "File path",
            "In final retrieval", "Text part", "Full source text",
        ), (15, 19, 32, 18, 42, 38, 40, 18, 11, 120))
        chunks = create_sheet(book, "Actual Retrieved Chunks", (
            "Question ID", "Stage", "Position in evidence", "Chunk ID", "Source ID", "File path", "Text part", "Full source text",
        ), (15, 22, 20, 42, 38, 40, 11, 120))
        graph = create_sheet(book, "Actual Retrieved Graph", (
            "Question ID", "Stage", "Record type", "Entity or source", "Relationship or entity type", "Target", "Description",
        ), (15, 20, 18, 48, 32, 48, 100))
        metrics_sheet = create_sheet(book, "Consolidated Metrics", headers, (16, 25, 42, 16, 12, 22, 17, 13, 85))
        for i, values in enumerate(metrics, 1):
            metrics_sheet.write_row(i, 0, values)
        ref_i = chunk_i = graph_i = 1
        for i, row in enumerate(rows, 1):
            final = row["evidence"]["final"]
            final_ids = {item.get("chunk_id") for item in final.get("chunks", [])}
            ids = gold_ids(row)
            matches = {(identifier, workspace, key): (reason, value) for identifier in ids
                       for reason, workspace, key, value in index[identifier.upper()]}
            plan = row["plan"]
            queries.write_row(i, 0, (row["id"], row["question"], row["query_type"], row["difficulty"], row["status"],
                                     plan.get("strategy"), row["strategy"], row["telemetry"].get("native_mode"),
                                     row["predicted_intent"], plan.get("method"), row["planned_depth"], row["actual_depth"],
                                     ", ".join(ids), ", ".join(row["retrieved_entities"]),
                                     json.dumps(row["gold_facts"], ensure_ascii=False), len(final_ids), len(matches),
                                     row["screenshot_fallback"], row["evidence_sufficient"], row["query_seconds"]))
            for (identifier, workspace, key), (reason, value) in matches.items():
                content = value.get("content") or ""
                for offset in range(0, max(len(content), 1), 16000):
                    reference.write_row(ref_i, 0, (row["id"], identifier, reason, workspace, key, value.get("source_id"),
                                                   value.get("file_path"), key in final_ids, offset // 16000 + 1,
                                                   content[offset:offset + 16000]))
                    ref_i += 1
            sources = {key: value for workspace in row["source_records"].values() for key, value in workspace.items()}
            for stage in ("final", "deterministic", "semantic", "semantic_filtered", "screenshot", "screenshot_filtered"):
                evidence = row["evidence"].get(stage, {})
                for position, item in enumerate(evidence.get("chunks", []), 1):
                    key = item.get("chunk_id")
                    full = sources.get(key, item)
                    content = full.get("content") or item.get("content") or ""
                    for offset in range(0, max(len(content), 1), 16000):
                        chunks.write_row(chunk_i, 0, (row["id"], stage, position, key, full.get("source_id"), full.get("file_path"),
                                                     offset // 16000 + 1, content[offset:offset + 16000]))
                        chunk_i += 1
                for kind in ("entities", "relationships"):
                    for item in evidence.get(kind, []):
                        graph.write_row(graph_i, 0, (row["id"], stage, kind, item.get("entity_name") or item.get("src_id"),
                                                     item.get("predicate") or item.get("keywords") or item.get("entity_type"),
                                                     item.get("tgt_id"), item.get("description")))
                        graph_i += 1
        for sheet, last, col in ((queries, len(rows), 19), (reference, ref_i - 1, 9), (chunks, chunk_i - 1, 7),
                                 (graph, graph_i - 1, 6), (metrics_sheet, len(metrics), 8)):
            sheet.autofilter(0, 0, last, col)


if __name__ == "__main__":
    main()
