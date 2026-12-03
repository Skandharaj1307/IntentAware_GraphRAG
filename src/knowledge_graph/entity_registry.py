"""Canonical entity naming, deduplication, pilot closure selection, and aggregates."""

from __future__ import annotations

import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from src.ingestion.csv_parser import ParsedCSVDataset, ParsedCSVRecord
from src.ingestion.log_parser import ParsedLogDataset, ParsedLogRecord
from src.knowledge_graph.ontology import (
    BuildProperties,
    DefectProperties,
    EntityType,
    EnvironmentProperties,
    ErrorSignatureProperties,
    FeatureProperties,
    KGEntity,
    ModuleProperties,
    RequirementProperties,
    SrsRequirementProperties,
    TestCaseProperties,
    TestExecutionProperties,
)


_WS_RE = re.compile(r"\s+")


def normalize_token(value: str) -> str:
    """Deterministically normalize internal/outer whitespace."""
    return _WS_RE.sub(" ", value).strip()


# ---- Canonical identity builders (Section 6.1) ----


def canonical_testcase_name(testcase_id: str) -> str:
    return f"TestCase {normalize_token(testcase_id)}"


def canonical_execution_name(execution_id: str) -> str:
    return f"TestExecution {normalize_token(execution_id)}"


def canonical_defect_name(defect_id: str) -> str:
    return f"Defect {normalize_token(defect_id)}"


def canonical_requirement_name(requirement_id: str) -> str:
    return f"Requirement {normalize_token(requirement_id)}"


def canonical_module_name(module: str) -> str:
    return f"Module {normalize_token(module)}"


def canonical_feature_name(module: str, feature: str) -> str:
    return f"Feature {normalize_token(module)} / {normalize_token(feature)}"


def canonical_build_name(build_id: str) -> str:
    return f"Build {normalize_token(build_id)}"


def canonical_environment_name(
    environment: str | None,
    browser: str | None,
    os_name: str | None,
) -> str | None:
    """Build Environment canonical name from available parts without inventing missing ones."""
    parts = [
        normalize_token(p)
        for p in (environment, browser, os_name)
        if p is not None and normalize_token(p)
    ]
    if not parts:
        return None
    return f"Environment {' / '.join(parts)}"


def canonical_error_signature_name(exception_class: str, module: str) -> str:
    return f"ErrorSignature {normalize_token(exception_class)} in {normalize_token(module)}"


@dataclass(slots=True)
class PilotSelectionStats:
    """Summary of pilot seed selection and supporting relationship closure."""

    random_seed: int
    seed_defect_count: int
    supporting_execution_count: int
    supporting_testcase_count: int
    supporting_log_count: int


def select_pilot_slice(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
    seed_count: int | None = None,
    random_seed: int | None = None,
) -> tuple[ParsedCSVDataset, ParsedLogDataset, PilotSelectionStats]:
    """Reproducibly sample seed defects and take their CSV + log closure (Section 13.1)."""
    load_dotenv()
    if seed_count is None:
        seed_count = int(os.getenv("PILOT_RECORD_LIMIT", "500"))
    if random_seed is None:
        random_seed = int(os.getenv("PILOT_RANDOM_SEED", "42"))

    sorted_defects = sorted(csv_data.defects, key=lambda r: r.record_id)
    if seed_count > len(sorted_defects):
        raise ValueError(
            f"Requested pilot seed count {seed_count} exceeds defect count {len(sorted_defects)}"
        )

    rng = random.Random(random_seed)
    selected_defects = sorted(rng.sample(sorted_defects, seed_count), key=lambda r: r.record_id)
    selected_defect_ids = {r.record_id for r in selected_defects}

    exec_by_id = {r.record_id: r for r in csv_data.test_executions}
    tc_by_id = {r.record_id: r for r in csv_data.testcases}

    needed_exec_ids: set[str] = set()
    needed_tc_ids: set[str] = set()
    for d in selected_defects:
        ex_id = d.fields.get("linked_execution_id")
        tc_id = d.fields.get("linked_testcase_id")
        if ex_id and ex_id in exec_by_id:
            needed_exec_ids.add(ex_id)
            ex_tc = exec_by_id[ex_id].fields.get("testcase_id")
            if ex_tc and ex_tc in tc_by_id:
                needed_tc_ids.add(ex_tc)
        if tc_id and tc_id in tc_by_id:
            needed_tc_ids.add(tc_id)

    selected_execs = [exec_by_id[eid] for eid in sorted(needed_exec_ids)]
    selected_tcs = [tc_by_id[tid] for tid in sorted(needed_tc_ids)]

    # Include all failure log records referencing any selected defect (matched or conflicting).
    selected_logs = [r for r in log_data.records if r.bug_id in selected_defect_ids]

    pilot_csv = ParsedCSVDataset(
        testcases=selected_tcs,
        test_executions=selected_execs,
        defects=selected_defects,
        column_map=csv_data.column_map,
    )
    pilot_logs = ParsedLogDataset(
        records=selected_logs,
        skipped_empty_blocks=log_data.skipped_empty_blocks,
        files_processed=sorted({r.source_file for r in selected_logs}),
    )
    stats = PilotSelectionStats(
        random_seed=random_seed,
        seed_defect_count=len(selected_defects),
        supporting_execution_count=len(selected_execs),
        supporting_testcase_count=len(selected_tcs),
        supporting_log_count=len(selected_logs),
    )
    return pilot_csv, pilot_logs, stats


@dataclass
class EntityRegistry:
    """Canonical deduplicated registry of all entities and computed aggregates."""

    entities: dict[str, KGEntity] = field(default_factory=dict)
    duplicate_row_ids: int = 0
    duplicate_shared_mentions: int = 0
    testcase_module_by_id: dict[str, str] = field(default_factory=dict)
    counts_by_type: dict[EntityType, int] = field(default_factory=lambda: {et: 0 for et in EntityType})

    def register(self, entity: KGEntity, *, is_row_entity: bool) -> KGEntity:
        """Insert or merge provenance into an existing canonical entity."""
        existing = self.entities.get(entity.entity_name)
        if existing is None:
            self.entities[entity.entity_name] = entity
            self.counts_by_type[entity.entity_type] += 1
            return entity

        if existing.entity_type != entity.entity_type:
            raise ValueError(
                f"Entity name collision across types for '{entity.entity_name}': "
                f"{existing.entity_type.value} vs {entity.entity_type.value}"
            )

        if is_row_entity:
            self.duplicate_row_ids += 1
        else:
            self.duplicate_shared_mentions += 1

        seen_sources = set(existing.source_ids)
        for sid in entity.source_ids:
            if sid not in seen_sources:
                existing.source_ids.append(sid)
                seen_sources.add(sid)

        seen_paths = set(existing.file_paths)
        for fp in entity.file_paths:
            if fp not in seen_paths:
                existing.file_paths.append(fp)
                seen_paths.add(fp)

        return existing

    def get(self, entity_name: str) -> KGEntity | None:
        return self.entities.get(entity_name)

    def by_type(self, entity_type: EntityType) -> list[KGEntity]:
        return [e for e in self.entities.values() if e.entity_type == entity_type]

    def apply_error_signature_validation(
        self,
        sig_stats: dict[str, dict[str, Any]],
    ) -> None:
        """Update ErrorSignature properties with validated/conflict/defect counts from validator."""
        for sig_name, stats in sig_stats.items():
            ent = self.entities.get(sig_name)
            if ent is None or ent.entity_type != EntityType.ERROR_SIGNATURE:
                raise KeyError(f"Unknown ErrorSignature in validation stats: {sig_name}")
            ent.properties["n_validated"] = int(stats["n_validated"])
            ent.properties["n_conflict"] = int(stats["n_conflict"])
            ent.properties["n_defects"] = int(stats["n_defects"])


def _safe_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _register_testcases(
    registry: EntityRegistry,
    testcases: list[ParsedCSVRecord],
) -> tuple[
    dict[str, set[str]],
    dict[str, int],
    dict[str, int],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, int],
]:
    mod_features: dict[str, set[str]] = defaultdict(set)
    mod_tc_counts: dict[str, int] = Counter()
    feat_tc_counts: dict[str, int] = Counter()
    req_epics: dict[str, set[str]] = defaultdict(set)
    req_stories: dict[str, set[str]] = defaultdict(set)
    req_tc_counts: dict[str, int] = Counter()

    for rec in testcases:
        f = rec.fields
        tc_id = normalize_token(rec.record_id)
        module = normalize_token(f["module"] or "")
        feature = normalize_token(f["feature"] or "")
        if not module or not feature:
            raise ValueError(f"TestCase {tc_id} missing required module or feature")

        source_id = f"testcases:{tc_id}"
        registry.testcase_module_by_id[tc_id] = module

        tc_props = TestCaseProperties(
            test_case_id=tc_id,
            requirement_id=f.get("requirement_id"),
            epic=f.get("epic"),
            story=f.get("story"),
            module=module,
            submodule=f.get("submodule"),
            feature=feature,
            priority=f.get("priority"),
            severity=f.get("severity"),
            risk=f.get("risk"),
            component=f.get("component"),
            status=f.get("status"),
            automation_status=f.get("automation_status"),
            automation_framework=f.get("automation_framework"),
            execution_frequency=f.get("execution_frequency"),
            tester=f.get("tester"),
            created_date=f.get("created_date"),
            updated_date=f.get("updated_date"),
            release=f.get("release"),
            environment=f.get("environment"),
            acceptance_criteria=f.get("acceptance_criteria"),
        )
        registry.register(
            KGEntity(
                entity_name=canonical_testcase_name(tc_id),
                entity_type=EntityType.TEST_CASE,
                source_ids=[source_id],
                file_paths=[rec.source_file],
                properties=tc_props.model_dump(),
            ),
            is_row_entity=True,
        )

        mod_name = canonical_module_name(module)
        registry.register(
            KGEntity(
                entity_name=mod_name,
                entity_type=EntityType.MODULE,
                source_ids=[source_id],
                file_paths=[rec.source_file],
                properties=ModuleProperties(name=module).model_dump(),
            ),
            is_row_entity=False,
        )
        mod_features[module].add(feature)
        mod_tc_counts[module] += 1

        feat_name = canonical_feature_name(module, feature)
        registry.register(
            KGEntity(
                entity_name=feat_name,
                entity_type=EntityType.FEATURE,
                source_ids=[source_id],
                file_paths=[rec.source_file],
                properties=FeatureProperties(module=module, feature=feature).model_dump(),
            ),
            is_row_entity=False,
        )
        feat_tc_counts[feat_name] += 1

        req_id = f.get("requirement_id")
        if req_id:
            req_id_norm = normalize_token(req_id)
            req_name = canonical_requirement_name(req_id_norm)
            registry.register(
                KGEntity(
                    entity_name=req_name,
                    entity_type=EntityType.REQUIREMENT,
                    source_ids=[source_id],
                    file_paths=[rec.source_file],
                    properties=RequirementProperties(requirement_id=req_id_norm).model_dump(),
                ),
                is_row_entity=False,
            )
            req_tc_counts[req_name] += 1
            if f.get("epic"):
                req_epics[req_name].add(normalize_token(f["epic"]))  # type: ignore[arg-type]
            if f.get("story"):
                req_stories[req_name].add(normalize_token(f["story"]))  # type: ignore[arg-type]

    return mod_features, mod_tc_counts, feat_tc_counts, req_epics, req_stories, req_tc_counts


def _register_executions(
    registry: EntityRegistry,
    executions: list[ParsedCSVRecord],
) -> tuple[
    dict[str, int],
    dict[str, int],
    dict[str, int],
    dict[str, Counter[str]],
]:
    mod_exec_counts: dict[str, int] = Counter()
    build_exec_counts: dict[str, int] = Counter()
    env_exec_counts: dict[str, int] = Counter()
    env_status_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in executions:
        f = rec.fields
        exec_id = normalize_token(rec.record_id)
        tc_id = normalize_token(f.get("testcase_id") or "")
        build_id = normalize_token(f["build"]) if f.get("build") else None
        env_part = f.get("environment")
        browser = f.get("browser")
        os_name = f.get("os")
        status = f.get("status")
        source_id = f"test_execution:{exec_id}"

        exec_props = TestExecutionProperties(
            execution_id=exec_id,
            testcase_id=tc_id,
            build=build_id,
            execution_date=f.get("execution_date"),
            tester=f.get("tester"),
            environment=env_part,
            browser=browser,
            os=os_name,
            duration_seconds=_safe_int(f.get("duration")),
            status=status,
        )
        registry.register(
            KGEntity(
                entity_name=canonical_execution_name(exec_id),
                entity_type=EntityType.TEST_EXECUTION,
                source_ids=[source_id],
                file_paths=[rec.source_file],
                properties=exec_props.model_dump(),
            ),
            is_row_entity=True,
        )

        tc_module = registry.testcase_module_by_id.get(tc_id)
        if tc_module:
            mod_exec_counts[tc_module] += 1

        if build_id:
            b_name = canonical_build_name(build_id)
            registry.register(
                KGEntity(
                    entity_name=b_name,
                    entity_type=EntityType.BUILD,
                    source_ids=[source_id],
                    file_paths=[rec.source_file],
                    properties=BuildProperties(build_id=build_id).model_dump(),
                ),
                is_row_entity=False,
            )
            build_exec_counts[b_name] += 1

        env_name = canonical_environment_name(env_part, browser, os_name)
        if env_name:
            raw_env_label = env_name.removeprefix("Environment ")
            registry.register(
                KGEntity(
                    entity_name=env_name,
                    entity_type=EntityType.ENVIRONMENT,
                    source_ids=[source_id],
                    file_paths=[rec.source_file],
                    properties=EnvironmentProperties(
                        name=raw_env_label,
                        environment=normalize_token(env_part) if env_part else None,
                        browser=normalize_token(browser) if browser else None,
                        os=normalize_token(os_name) if os_name else None,
                    ).model_dump(),
                ),
                is_row_entity=False,
            )
            env_exec_counts[env_name] += 1
            if status:
                env_status_counts[env_name][normalize_token(status)] += 1

    return mod_exec_counts, build_exec_counts, env_exec_counts, env_status_counts


def _register_defects(
    registry: EntityRegistry,
    defects: list[ParsedCSVRecord],
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    mod_defect_counts: dict[str, int] = Counter()
    build_found_counts: dict[str, int] = Counter()
    build_fixed_counts: dict[str, int] = Counter()

    for rec in defects:
        f = rec.fields
        defect_id = normalize_token(rec.record_id)
        source_id = f"defects:{defect_id}"
        found_build = normalize_token(f["found_build"]) if f.get("found_build") else None
        fixed_build = normalize_token(f["fixed_build"]) if f.get("fixed_build") else None
        module = normalize_token(f["module"]) if f.get("module") else None

        defect_props = DefectProperties(
            defect_id=defect_id,
            linked_testcase_id=normalize_token(f["linked_testcase_id"]) if f.get("linked_testcase_id") else None,
            linked_execution_id=normalize_token(f["linked_execution_id"]) if f.get("linked_execution_id") else None,
            title=f.get("title"),
            severity=f.get("severity"),
            priority=f.get("priority"),
            module=module,
            status=f.get("status"),
            assigned_to=f.get("assigned_to"),
            reported_by=f.get("reported_by"),
            created_date=f.get("created_date"),
            resolved_date=f.get("resolved_date"),
            reported_root_cause=f.get("reported_root_cause"),
            bug_type=f.get("bug_type"),
            reproducibility=f.get("reproducibility"),
            found_build=found_build,
            fixed_build=fixed_build,
            regression=f.get("regression"),
            environment=f.get("environment"),
            developer=f.get("developer"),
            fix_version=f.get("fix_version"),
        )
        registry.register(
            KGEntity(
                entity_name=canonical_defect_name(defect_id),
                entity_type=EntityType.DEFECT,
                source_ids=[source_id],
                file_paths=[rec.source_file],
                properties=defect_props.model_dump(),
            ),
            is_row_entity=True,
        )

        if module:
            mod_defect_counts[module] += 1

        if found_build:
            fb_name = canonical_build_name(found_build)
            registry.register(
                KGEntity(
                    entity_name=fb_name,
                    entity_type=EntityType.BUILD,
                    source_ids=[source_id],
                    file_paths=[rec.source_file],
                    properties=BuildProperties(build_id=found_build).model_dump(),
                ),
                is_row_entity=False,
            )
            build_found_counts[fb_name] += 1

        if fixed_build:
            fxb_name = canonical_build_name(fixed_build)
            registry.register(
                KGEntity(
                    entity_name=fxb_name,
                    entity_type=EntityType.BUILD,
                    source_ids=[source_id],
                    file_paths=[rec.source_file],
                    properties=BuildProperties(build_id=fixed_build).model_dump(),
                ),
                is_row_entity=False,
            )
            build_fixed_counts[fxb_name] += 1

    return mod_defect_counts, build_found_counts, build_fixed_counts


def _register_error_signatures(
    registry: EntityRegistry,
    logs: list[ParsedLogRecord],
) -> dict[str, int]:
    mod_log_counts: dict[str, int] = Counter()
    sig_log_counts: dict[str, int] = Counter()
    sig_http_counts: dict[str, Counter[str]] = defaultdict(Counter)
    sig_messages: dict[str, set[str]] = defaultdict(set)

    for rec in logs:
        module = normalize_token(rec.module)
        exc_class = normalize_token(rec.exception_class)
        sig_name = canonical_error_signature_name(exc_class, module)
        mod_log_counts[module] += 1
        sig_log_counts[sig_name] += 1
        if rec.http_status:
            sig_http_counts[sig_name][normalize_token(rec.http_status)] += 1
        sig_messages[sig_name].add(rec.normalized_message)

        registry.register(
            KGEntity(
                entity_name=sig_name,
                entity_type=EntityType.ERROR_SIGNATURE,
                source_ids=[rec.source_id],
                file_paths=[rec.file_path],
                properties=ErrorSignatureProperties(
                    exception_class=exc_class,
                    module=module,
                    normalized_message=rec.normalized_message,
                ).model_dump(),
            ),
            is_row_entity=False,
        )

    for sig_name, count in sig_log_counts.items():
        ent = registry.entities[sig_name]
        msgs = sorted(sig_messages[sig_name])
        ent.properties["normalized_message"] = msgs[0] if len(msgs) == 1 else "; ".join(msgs)
        ent.properties["n_log_records"] = count
        ent.properties["http_status_counts"] = dict(sorted(sig_http_counts[sig_name].items()))

    return mod_log_counts


def build_entity_registry(
    csv_data: ParsedCSVDataset,
    log_data: ParsedLogDataset,
) -> EntityRegistry:
    """Build the deduplicated canonical entity registry and compute aggregates."""
    registry = EntityRegistry()

    (
        mod_features,
        mod_tc_counts,
        feat_tc_counts,
        req_epics,
        req_stories,
        req_tc_counts,
    ) = _register_testcases(registry, csv_data.testcases)

    mod_exec_counts, build_exec_counts, env_exec_counts, env_status_counts = _register_executions(
        registry, csv_data.test_executions
    )
    mod_defect_counts, build_found_counts, build_fixed_counts = _register_defects(
        registry, csv_data.defects
    )
    mod_log_counts = _register_error_signatures(registry, log_data.records)

    # Finalize shared entity aggregate counts
    for ent in registry.entities.values():
        p = ent.properties
        if ent.entity_type == EntityType.MODULE:
            m = p["name"]
            p["n_features"] = len(mod_features.get(m, set()))
            p["n_testcases"] = mod_tc_counts.get(m, 0)
            p["n_executions"] = mod_exec_counts.get(m, 0)
            p["n_defects"] = mod_defect_counts.get(m, 0)
            p["n_log_records"] = mod_log_counts.get(m, 0)
        elif ent.entity_type == EntityType.FEATURE:
            p["n_testcases"] = feat_tc_counts.get(ent.entity_name, 0)
        elif ent.entity_type == EntityType.REQUIREMENT:
            p["epics"] = sorted(req_epics.get(ent.entity_name, set()))
            p["stories"] = sorted(req_stories.get(ent.entity_name, set()))
            p["n_testcases"] = req_tc_counts.get(ent.entity_name, 0)
        elif ent.entity_type == EntityType.BUILD:
            p["n_executions"] = build_exec_counts.get(ent.entity_name, 0)
            p["n_found"] = build_found_counts.get(ent.entity_name, 0)
            p["n_fixed"] = build_fixed_counts.get(ent.entity_name, 0)
        elif ent.entity_type == EntityType.ENVIRONMENT:
            p["n_executions"] = env_exec_counts.get(ent.entity_name, 0)
            p["status_counts"] = dict(sorted(env_status_counts.get(ent.entity_name, Counter()).items()))

    return registry


def srs_source_id(data_version: str, block_id: str) -> str:
    return f"srs_{data_version}:{block_id}"


def build_srs_entity_registry(
    blocks: dict[str, list[dict[str, Any]]],
    module_map: dict[str, Any],
    process_map: dict[str, Any],
    vocabulary: dict[str, Any],
    *,
    existing_entities: Iterable[dict[str, Any]],
    csv_requirement_ids: Iterable[str],
    linked_object_names: set[str],
    data_version: str,
    source_file: str,
) -> EntityRegistry:
    """Register offline SRS entities and resolve module references against the existing KG."""
    existing_modules: set[str] = set()
    existing_requirements = {canonical_requirement_name(rid) for rid in csv_requirement_ids}
    for entity in existing_entities:
        if entity["entity_type"] == EntityType.MODULE:
            existing_modules.add(entity["entity_name"])
        elif entity["entity_type"] == EntityType.REQUIREMENT:
            existing_requirements.add(entity["entity_name"])

    requirements = [block for kind in ("fr", "nfr", "br") for block in blocks[kind]]
    requirement_names = {canonical_requirement_name(block["id"]) for block in requirements}
    collisions = sorted(requirement_names & existing_requirements)
    if collisions:
        raise ValueError(f"SRS requirement names collide with existing requirements: {', '.join(collisions)}")

    families = module_map["families"]
    overrides = module_map["requirement_overrides"]
    fr_ids = {block["id"] for block in blocks["fr"]}
    unknown_overrides = sorted(overrides.keys() - fr_ids)
    if unknown_overrides:
        raise ValueError(f"Module overrides reference unknown FR IDs: {', '.join(unknown_overrides)}")
    mapped_modules = {
        f"Module {module}"
        for module in (*families.values(), *overrides.values())
        if module is not None
    }
    mapped_modules.update(f"Module {link['module']}" for link in process_map["module_process_mappings"])
    missing_modules = sorted(mapped_modules - existing_modules)
    if missing_modules:
        raise ValueError(f"SRS maps reference unknown module entities: {', '.join(missing_modules)}")

    object_entries = {entry["canonical_name"]: entry for entry in vocabulary["business_objects"]}
    unknown_objects = sorted(linked_object_names - object_entries.keys())
    if unknown_objects:
        raise ValueError(f"Linked objects are absent from the approved vocabulary: {', '.join(unknown_objects)}")
    chapters = {block["id"] for block in blocks["chapter"]}
    registry = EntityRegistry()

    for block in requirements:
        rid = block["id"]
        kind = block["block_type"].upper()
        properties = SrsRequirementProperties(requirement_id=rid, kind=kind).model_dump()
        if kind == "FR":
            family = block["family"]
            if family not in families:
                raise ValueError(f"No approved module mapping for SRS family {family}")
            module = overrides.get(rid, families[family])
            if module is not None:
                properties["module"] = module
        registry.register(
            KGEntity(
                entity_name=canonical_requirement_name(rid),
                entity_type=EntityType.REQUIREMENT,
                source_ids=[srs_source_id(data_version, rid)],
                file_paths=[source_file],
                properties=properties,
            ),
            is_row_entity=True,
        )

    for process in process_map["processes"]:
        registry.register(
            KGEntity(
                entity_name=f"BusinessProcess {process['name']}",
                entity_type=EntityType.BUSINESS_PROCESS,
                source_ids=[srs_source_id(data_version, process["section"])],
                file_paths=[source_file],
                properties={"name": process["name"], "text": process["text"]},
            ),
            is_row_entity=True,
        )

    for name in sorted(linked_object_names):
        entry = object_entries[name]
        chapter_ids = entry["chapters"]
        if not chapter_ids or set(chapter_ids) - chapters:
            raise ValueError(f"Business object {name} must cite existing SRS chapters")
        registry.register(
            KGEntity(
                entity_name=f"BusinessObject {name}",
                entity_type=EntityType.BUSINESS_OBJECT,
                source_ids=[srs_source_id(data_version, chapter_id) for chapter_id in chapter_ids],
                file_paths=[source_file],
                properties={
                    "name": name,
                    "chapters": list(chapter_ids),
                    "glossary_definition": entry.get("glossary_definition"),
                },
            ),
            is_row_entity=False,
        )
    return registry


def main() -> int:
    from src.ingestion.csv_parser import parse_csv_sources
    from src.ingestion.log_parser import parse_failure_logs

    csv_data = parse_csv_sources()
    log_data = parse_failure_logs()

    pilot_csv, pilot_logs, pilot_stats = select_pilot_slice(csv_data, log_data)
    pilot_registry = build_entity_registry(pilot_csv, pilot_logs)

    print("=== Entity Registry Test Run (Pilot Slice) ===")
    print(f"Pilot selection: {pilot_stats}")
    print(
        "Entity counts by type:",
        {et.value: pilot_registry.counts_by_type[et] for et in EntityType},
    )
    print(f"Total unique entities: {len(pilot_registry.entities)}")
    print(
        f"Duplicate row IDs: {pilot_registry.duplicate_row_ids}, "
        f"Shared entity merges: {pilot_registry.duplicate_shared_mentions}"
    )

    sample_mod = pilot_registry.by_type(EntityType.MODULE)[0]
    sample_sig = pilot_registry.by_type(EntityType.ERROR_SIGNATURE)[0]
    sample_env = pilot_registry.by_type(EntityType.ENVIRONMENT)[0]
    print(f"Sample Module properties: {sample_mod.entity_name} -> {sample_mod.properties}")
    print(f"Sample ErrorSignature properties: {sample_sig.entity_name} -> {sample_sig.properties}")
    print(f"Sample Environment properties: {sample_env.entity_name} -> {sample_env.properties}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
