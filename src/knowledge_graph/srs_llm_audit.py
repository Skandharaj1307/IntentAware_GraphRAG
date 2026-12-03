"""Audit SRS mappings and existing object candidates without editing the graph."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

from src.ingestion.srs_parser import SrsParserSettings, load_srs_blocks
from src.knowledge_graph.structured_extractor import (
    SrsObjectLinkPolicy,
    _SRS_FIELDS,
    propose_srs_object_links,
    srs_object_module_context,
)
from src.llm.endpoint import OllamaEndpoint, OllamaUnavailableError


ROOT = Path(__file__).resolve().parents[2]
PROMPT_VERSION = "srs_audit_v1"
PROPOSAL_COLUMNS = ("requirement_id", "object", "quote", "matched_by", "status", "approved")
REVIEW_COLUMNS = (
    "audit_type", "requirement_id", "requirement_type", "deterministic_module", "llm_suggested_module",
    "object", "quote", "sense_ok", "result",
)


@dataclass(frozen=True, slots=True)
class AuditItem:
    requirement_id: str
    kind: str
    fields: dict[str, str]
    object_name: str = ""
    matched_phrase: str = ""
    allowed_aliases: tuple[str, ...] = ()

    def payload(self) -> dict[str, Any]:
        item: dict[str, Any] = {"requirement_id": self.requirement_id, "fields": self.fields}
        if self.object_name:
            item.update(object=self.object_name, matched_phrase=self.matched_phrase, approved_aliases=self.allowed_aliases)
        return item


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _baseline_paths(processed: Path) -> dict[Path, str]:
    manifest_path = processed / "srs_ingestion_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["status"] != "not_inserted" or manifest["batches"]:
        raise ValueError("The SRS manifest must record an offline, uninserted baseline.")
    snapshot = json.loads((processed / "baseline_snapshot.json").read_bytes())
    return {
        manifest_path: hashlib.sha256(manifest_bytes).hexdigest(),
        processed / "srs_blocks.jsonl": manifest["parsed_blocks_sha256"],
        **{processed / name: digest for name, digest in manifest["artifact_sha256"].items()},
        **{ROOT / "config" / name: digest for name, digest in manifest["config_sha256"].items()},
        **{
            processed / name: meta["sha256"]
            for name, meta in snapshot["processed_files"].items() if meta["is_core"]
        },
    }


def _verify_baseline(hashes: dict[Path, str]) -> None:
    changed = [str(path) for path, expected in hashes.items() if _digest(path) != expected]
    if changed:
        raise ValueError(f"Approved baseline digest mismatch: {', '.join(changed)}")


def _atomic_write(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(content)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _csv_bytes(columns: tuple[str, ...], rows: list[dict[str, Any]], *, header: bool) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _read_proposals(content: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != list(PROPOSAL_COLUMNS):
        raise ValueError("The deterministic review CSV does not have the six approved R6 columns.")
    rows = list(reader)
    keys = [(r["requirement_id"], r["object"], r["matched_by"] == "llm") for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("The review CSV contains duplicate requirement/object rows from the same source.")
    return rows


def _prepare_audit(
    blocks: dict[str, list[dict[str, Any]]],
    module_map: dict[str, Any],
    vocabulary: dict[str, Any],
    policy: SrsObjectLinkPolicy,
    proposal_rows: list[dict[str, str]],
) -> tuple[list[AuditItem], list[AuditItem], dict[str, str | None], set[str], set[str]]:
    proposals = propose_srs_object_links(blocks, vocabulary, module_map, policy)
    expected = {}
    for proposal in proposals:
        approval = "yes" if proposal.policy_decision == "approved_row" else "" if proposal.is_accepted else "no"
        status = "auto_accepted" if proposal.is_accepted and not approval else "needs_review"
        expected[proposal.requirement_id, proposal.object] = (proposal.quote, proposal.matched_by, status, approval)
    actual = {
        (r["requirement_id"], r["object"]): (r["quote"], r["matched_by"], r["status"], r["approved"])
        for r in proposal_rows if r["matched_by"] != "llm"
    }
    if actual != expected:
        raise ValueError("The deterministic proposal CSV differs from the approved matcher and policy decisions.")

    items = {}
    for kind, fields in _SRS_FIELDS.items():
        for block in blocks[kind]:
            evidence = {label: block[key] for label, key in fields if block.get(key)}
            for key, label in (("main_flow", "Main flow"), ("exception_handling", "Exception handling")):
                if block.get(key):
                    evidence[label] = block[key]
            rid = block["id"]
            items[rid] = AuditItem(rid, kind.upper(), evidence)

    requirements_linked = {p.requirement_id for p in proposals if p.is_accepted}
    unlinked_frs = {rid for rid, item in items.items() if item.kind == "FR"} - requirements_linked
    aliases = {
        entry["canonical_name"]: tuple(sorted({entry["canonical_name"].casefold(), *entry["aliases"]}))
        for entry in vocabulary["business_objects"]
    }
    candidates = [
        AuditItem(p.requirement_id, items[p.requirement_id].kind, items[p.requirement_id].fields,
                  p.object, p.quote, aliases[p.object])
        for p in proposals if not p.is_accepted
    ]
    without_candidates = unlinked_frs - {item.requirement_id for item in candidates}
    module_assignments, _ = srs_object_module_context(blocks, module_map, vocabulary)
    return list(items.values()), candidates, module_assignments, requirements_linked, without_candidates


def _schema(kind: str, modules: tuple[str, ...], exact_item: AuditItem | None = None) -> dict[str, Any]:
    text = {"type": "string"}
    properties = {"requirement_id": text}
    if kind == "module":
        properties.update(module={"type": "string", "enum": modules}, quote=text)
    else:
        properties.update(object=text, alias_quote=text, sense_ok={"type": "boolean"})
    if exact_item is not None:
        for name, value in (
            ("requirement_id", exact_item.requirement_id),
            ("object", exact_item.object_name),
            ("alias_quote", exact_item.matched_phrase),
        ):
            properties[name] = {"type": "string", "enum": [value]}
    return {
        "type": "object",
        "properties": {"results": {"type": "array", "items": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
        }}},
        "required": ["results"],
        "additionalProperties": False,
    }


def _validated(item: AuditItem, kind: str, row: Any, modules: tuple[str, ...]) -> bool:
    keys = {"requirement_id", "module", "quote"} if kind == "module" else {"requirement_id", "object", "alias_quote", "sense_ok"}
    if not isinstance(row, dict) or row.keys() != keys or row["requirement_id"] != item.requirement_id:
        return False
    quote = row["quote"] if kind == "module" else row["alias_quote"]
    if not isinstance(quote, str) or not quote.strip() or not any(quote in value for value in item.fields.values()):
        return False
    if kind == "module":
        return row["module"] in modules
    if row["object"] != item.object_name or type(row["sense_ok"]) is not bool:
        return False
    return any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", quote, re.IGNORECASE)
        for alias in item.allowed_aliases
    ) and re.search(rf"(?<!\w){re.escape(item.matched_phrase)}(?!\w)", quote, re.IGNORECASE) is not None


def _result_key(row: Any, kind: str) -> tuple[str, str] | None:
    if not isinstance(row, dict):
        return None
    rid = row.get("requirement_id")
    name = row.get("object") if kind != "module" else ""
    return (rid, name) if isinstance(rid, str) and isinstance(name, str) else None


def _messages(
    kind: str, items: list[AuditItem], modules: tuple[str, ...], *, exact_quote: bool = False
) -> list[dict[str, str]]:
    if kind == "module":
        instruction = (
            "For each independent SRS requirement, select its primary accountable Odoo module from approved_modules. "
            "Use none for cross-cutting requirements or when no approved module is supported. "
            "Return its exact requirement_id, module, and a short verbatim quote from a single field."
        )
        data = {"approved_modules": modules, "requirements": [item.payload() for item in items]}
    else:
        instruction = (
            "Judge the one supplied candidate for each SRS record. Set sense_ok true only when the matched_phrase "
            "denotes that exact business record type in this requirement. Return false for generic, different, or unclear senses. "
            "Every result, including false, must echo requirement_id and object exactly and quote a contiguous verbatim "
            "excerpt of one source field containing the matched phrase. Do not suggest other objects."
        )
        data = {"candidates": [item.payload() for item in items]}
        if exact_quote:
            instruction += " For alias_quote, copy the supplied matched_phrase exactly, even for a false judgment."
    return [
        {"role": "system", "content": instruction + " Return one JSON results array with exactly one result per input."},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False, sort_keys=True)},
    ]


class Audit:
    def __init__(self, endpoint: OllamaEndpoint, modules: tuple[str, ...], batch_size: int) -> None:
        self.endpoint = endpoint
        self.modules = modules
        self.batch_size = batch_size
        self.calls = 0
        self.cache_hits = 0
        self.outcomes: Counter[tuple[str, str, str]] = Counter()
        self.cache = endpoint.settings.cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, item: AuditItem, kind: str, *, exact_quote: bool = False) -> Path:
        payload = {
            "version": f"{PROMPT_VERSION}_exact_quote" if exact_quote else PROMPT_VERSION,
            "model": self.endpoint.settings.model,
            "context": self.endpoint.settings.num_ctx,
            "seed": self.endpoint.settings.seed,
            "temperature": 0,
            "messages": _messages(kind, [item], self.modules, exact_quote=exact_quote),
            "schema": _schema(kind, self.modules, item if exact_quote else None),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache / f"srs_audit_{digest}.json"

    async def evaluate(
        self, kind: str, items: list[AuditItem], *, exact_quote: bool = False
    ) -> list[tuple[AuditItem, dict[str, Any]]]:
        valid = []
        waiting = []
        for item in items:
            paths = [self._cache_path(item, kind)]
            if kind == "object":
                paths.append(self._cache_path(item, kind, exact_quote=True))
            for path in paths:
                if not path.exists():
                    continue
                try:
                    row = json.loads(path.read_bytes())
                except (ValueError, UnicodeError):
                    row = None
                if _validated(item, kind, row, self.modules):
                    self.cache_hits += 1
                    self.outcomes[kind, item.kind, "valid"] += 1
                    valid.append((item, row))
                    break
            else:
                waiting.append(item)
        batch_size = 1 if exact_quote else self.batch_size
        for start in range(0, len(waiting), batch_size):
            batch = waiting[start:start + batch_size]
            self.calls += 1
            try:
                raw = await self.endpoint.chat(
                    _messages(kind, batch, self.modules, exact_quote=exact_quote),
                    schema=_schema(kind, self.modules, batch[0] if exact_quote else None),
                    prompt_version=f"{PROMPT_VERSION}_exact_quote" if exact_quote else PROMPT_VERSION,
                    temperature=0.0, use_cache=False,
                )
                response = json.loads(raw)
            except OllamaUnavailableError as exc:
                for item in batch:
                    self.outcomes[kind, item.kind, "failed"] += 1
                print(f"{kind} batch {start // batch_size + 1}: request failed ({type(exc).__name__})", flush=True)
                continue
            except ValueError:
                response = None
            rows = response.get("results") if isinstance(response, dict) and response.keys() == {"results"} else None
            expected_keys = {(item.requirement_id, item.object_name) for item in batch}
            indexed: dict[tuple[str, str], list[Any]] = {}
            if isinstance(rows, list):
                for row in rows:
                    key = _result_key(row, kind)
                    if key not in expected_keys:
                        indexed.clear()
                        break
                    indexed.setdefault(key, []).append(row)
            for item in batch:
                matches = indexed.get((item.requirement_id, item.object_name), [])
                if (
                    len(matches) != 1
                    or not _validated(item, kind, matches[0], self.modules)
                    or (exact_quote and matches[0]["alias_quote"] != item.matched_phrase)
                ):
                    self.outcomes[kind, item.kind, "invalid"] += 1
                    continue
                row = matches[0]
                _atomic_write(
                    self._cache_path(item, kind, exact_quote=exact_quote),
                    (json.dumps(row, ensure_ascii=False) + "\n").encode(),
                )
                self.outcomes[kind, item.kind, "valid"] += 1
                valid.append((item, row))
            print(f"{kind}: checked {min(start + len(batch), len(waiting))}/{len(waiting)} uncached items", flush=True)
        return valid


async def run(*, retry_exact_quotes: bool = False) -> int:
    settings = SrsParserSettings.from_env()
    if os.getenv("SRS_LLM_AUDIT_ENABLED", "false").lower() != "true":
        print("SRS LLM audit is disabled. No audit requests were made.")
        return 0
    batch_size = int(os.getenv("SRS_LLM_AUDIT_BATCH_SIZE", "5"))
    if batch_size < 1:
        raise ValueError("SRS_LLM_AUDIT_BATCH_SIZE must be positive.")
    if float(os.getenv("SRS_LLM_AUDIT_TEMPERATURE", "0.0")) != 0:
        raise ValueError("The approved SRS audit uses temperature 0.")
    baseline = _baseline_paths(settings.processed_dir)
    _verify_baseline(baseline)
    config = ROOT / "config"
    module_map = yaml.safe_load((config / "srs_module_map.yaml").read_bytes())
    vocabulary = yaml.safe_load((config / "srs_business_objects.yaml").read_bytes())
    policy = SrsObjectLinkPolicy.load(config / "srs_object_link_policy.yaml")
    approved_modules = {
        name for name in (*module_map["families"].values(), *module_map["requirement_overrides"].values())
        if name is not None
    }
    modules = (*sorted(approved_modules), "none")
    proposal_path = settings.processed_dir / "srs_object_link_proposals.csv"
    original_proposals = proposal_path.read_bytes()
    proposals = _read_proposals(original_proposals)
    blocks = load_srs_blocks(settings.processed_dir / "srs_blocks.jsonl")
    items, candidates, deterministic_modules, linked_requirements, without_candidates = _prepare_audit(
        blocks, module_map, vocabulary, policy, proposals,
    )
    audit = Audit(OllamaEndpoint(), modules, batch_size)
    module_results = await audit.evaluate("module", items)
    object_results = await audit.evaluate("object", candidates, exact_quote=retry_exact_quotes)
    report_rows = []
    proposals_to_append = []
    agreements: Counter[str] = Counter()
    for item, row in sorted(module_results, key=lambda pair: pair[0].requirement_id):
        assigned = deterministic_modules.get(item.requirement_id) or "none"
        if assigned == row["module"]:
            agreements[item.kind] += 1
        else:
            report_rows.append({
                "audit_type": "module", "requirement_id": item.requirement_id, "requirement_type": item.kind,
                "deterministic_module": assigned, "llm_suggested_module": row["module"], "quote": row["quote"],
                "result": "disagreement",
            })
    disagreements = list(report_rows)
    existing_llm = {(row["requirement_id"], row["object"]) for row in proposals if row["matched_by"] == "llm"}
    positive_frs = set()
    positive = 0
    for item, row in sorted(object_results, key=lambda pair: (pair[0].requirement_id, pair[0].object_name)):
        sense_ok = row["sense_ok"]
        report_rows.append({
            "audit_type": "object", "requirement_id": item.requirement_id, "requirement_type": item.kind,
            "object": item.object_name, "quote": row["alias_quote"], "sense_ok": str(sense_ok).lower(),
            "result": "positive" if sense_ok else "negative",
        })
        if sense_ok:
            positive += 1
            if item.kind == "FR":
                positive_frs.add(item.requirement_id)
            if (item.requirement_id, item.object_name) not in existing_llm:
                proposals_to_append.append({
                    "requirement_id": item.requirement_id, "object": item.object_name, "quote": row["alias_quote"],
                    "matched_by": "llm", "status": "needs_review", "approved": "",
                })

    _verify_baseline(baseline)
    if proposal_path.read_bytes() != original_proposals:
        raise ValueError("Proposal CSV changed during the audit. It was preserved.")
    if proposals_to_append:
        newline = b"" if original_proposals.endswith(b"\n") else b"\n"
        _atomic_write(proposal_path, original_proposals + newline + _csv_bytes(PROPOSAL_COLUMNS, proposals_to_append, header=False))
    _atomic_write(settings.processed_dir / "srs_llm_review.csv", _csv_bytes(REVIEW_COLUMNS, report_rows, header=True))
    _verify_baseline(baseline)

    fr_ids = {item.requirement_id for item in items if item.kind == "FR"}
    counts = {kind: Counter(outcome for (phase, _, outcome), n in audit.outcomes.items()
                            for _ in range(n) if phase == kind) for kind in ("module", "object")}
    valid_modules = Counter(item.kind for item, _ in module_results)
    print(json.dumps({
        "total_requirements_audited": len(items),
        "module_responses": counts["module"],
        "module_agreement": {
            kind: {"agreed": agreements[kind], "valid": valid_modules[kind],
                   "percent": 100 * agreements[kind] / valid_modules[kind] if valid_modules[kind] else None}
            for kind in ("FR", "NFR", "BR")
        },
        "overall_module_agreement": {
            "agreed": sum(agreements.values()), "valid": len(module_results),
            "percent": 100 * sum(agreements.values()) / len(module_results) if module_results else None,
        },
        "module_disagreements": disagreements,
        "object_candidates": len(candidates),
        "object_responses": counts["object"],
        "positive_sense_judgments": positive,
        "negative_sense_judgments": len(object_results) - positive,
        "new_proposals_awaiting_approval": len(proposals_to_append),
        "unlinked_frs_with_no_candidate": sorted(without_candidates),
        "potential_fr_object_coverage": {"linked": len(fr_ids & (linked_requirements | positive_frs)), "total": len(fr_ids)},
        "audit_llm_calls": audit.calls,
        "validated_cache_hits": audit.cache_hits,
        "baseline_sha256_verified": True,
        "manifest_status": "not_inserted",
    }, indent=2, ensure_ascii=False), flush=True)
    return int(any(counts[kind]["failed"] or counts[kind]["invalid"] for kind in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retry-exact-quotes", action="store_true",
        help="Retry uncached object judgments individually with a schema requiring the exact matched phrase.",
    )
    raise SystemExit(asyncio.run(run(retry_exact_quotes=parser.parse_args().retry_exact_quotes)))
