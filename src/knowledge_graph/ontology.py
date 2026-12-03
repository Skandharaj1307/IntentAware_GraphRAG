"""Fixed PRISM ontology, Pydantic models, and source_id prefix contracts."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EntityType(StrEnum):
    """Entity types permitted by Section 5 and the Phase 3 amendments."""

    TEST_CASE = "TestCase"
    TEST_EXECUTION = "TestExecution"
    DEFECT = "Defect"
    ERROR_SIGNATURE = "ErrorSignature"
    MODULE = "Module"
    FEATURE = "Feature"
    REQUIREMENT = "Requirement"
    BUILD = "Build"
    ENVIRONMENT = "Environment"
    BUSINESS_PROCESS = "BusinessProcess"
    BUSINESS_OBJECT = "BusinessObject"


ROW_ENTITY_TYPES: frozenset[EntityType] = frozenset(
    {
        EntityType.TEST_CASE,
        EntityType.TEST_EXECUTION,
        EntityType.DEFECT,
    }
)

SHARED_ENTITY_TYPES: frozenset[EntityType] = frozenset(
    {
        EntityType.MODULE,
        EntityType.FEATURE,
        EntityType.REQUIREMENT,
        EntityType.BUILD,
        EntityType.ENVIRONMENT,
        EntityType.ERROR_SIGNATURE,
        EntityType.BUSINESS_PROCESS,
        EntityType.BUSINESS_OBJECT,
    }
)


class RelationshipType(StrEnum):
    """Relationship types permitted by Section 5.2 and the Phase 3 amendments."""

    COVERED_BY = "COVERED_BY"
    BELONGS_TO = "BELONGS_TO"
    PART_OF = "PART_OF"
    EXECUTES = "EXECUTES"
    RAN_ON = "RAN_ON"
    USES_BUILD = "USES_BUILD"
    FOUND_IN_EXECUTION = "FOUND_IN_EXECUTION"
    FOUND_IN_BUILD = "FOUND_IN_BUILD"
    FIXED_IN_BUILD = "FIXED_IN_BUILD"
    HAS_SIGNATURE = "HAS_SIGNATURE"
    SUPPORTS = "SUPPORTS"
    PARTICIPATES_IN = "PARTICIPATES_IN"
    INVOLVES = "INVOLVES"


ALLOWED_RELATIONSHIPS: frozenset[tuple[EntityType, RelationshipType, EntityType]] = frozenset(
    {
        (EntityType.REQUIREMENT, RelationshipType.COVERED_BY, EntityType.TEST_CASE),
        (EntityType.TEST_CASE, RelationshipType.BELONGS_TO, EntityType.MODULE),
        (EntityType.TEST_CASE, RelationshipType.BELONGS_TO, EntityType.FEATURE),
        (EntityType.FEATURE, RelationshipType.PART_OF, EntityType.MODULE),
        (EntityType.TEST_EXECUTION, RelationshipType.EXECUTES, EntityType.TEST_CASE),
        (EntityType.TEST_EXECUTION, RelationshipType.RAN_ON, EntityType.ENVIRONMENT),
        (EntityType.TEST_EXECUTION, RelationshipType.USES_BUILD, EntityType.BUILD),
        (EntityType.DEFECT, RelationshipType.FOUND_IN_EXECUTION, EntityType.TEST_EXECUTION),
        (EntityType.DEFECT, RelationshipType.FOUND_IN_BUILD, EntityType.BUILD),
        (EntityType.DEFECT, RelationshipType.FIXED_IN_BUILD, EntityType.BUILD),
        (EntityType.DEFECT, RelationshipType.HAS_SIGNATURE, EntityType.ERROR_SIGNATURE),
        (EntityType.REQUIREMENT, RelationshipType.BELONGS_TO, EntityType.MODULE),
        (EntityType.REQUIREMENT, RelationshipType.SUPPORTS, EntityType.BUSINESS_PROCESS),
        (EntityType.MODULE, RelationshipType.PARTICIPATES_IN, EntityType.BUSINESS_PROCESS),
        (EntityType.REQUIREMENT, RelationshipType.INVOLVES, EntityType.BUSINESS_OBJECT),
    }
)

# Fixed active evidence prefixes. Versioned SRS IDs are checked separately.
ACTIVE_SOURCE_PREFIXES: tuple[str, ...] = (
    "defects:",
    "testcases:",
    "test_execution:",
    "logs_",
)

# Reserved evidence source_id prefixes for future extension (Section 4.1 extension contract)
RESERVED_SOURCE_PREFIXES: tuple[str, ...] = (
    "srs:",
    "screenshots:",
)

ALL_SOURCE_PREFIXES: tuple[str, ...] = ACTIVE_SOURCE_PREFIXES + RESERVED_SOURCE_PREFIXES
SRS_SOURCE_ID_RE = re.compile(r"srs_[^:\s]+:[^\s]+")
SRS_REQUIREMENT_ID_PATTERNS = {
    "FR": re.compile(r"FR-[A-Z]+-\d{3}"),
    "NFR": re.compile(r"NFR-\d{3}"),
    "BR": re.compile(r"BR-\d{3}"),
}


def is_valid_source_id(source_id: str, *, allow_reserved: bool = False) -> bool:
    """Accept versioned SRS IDs and the existing active or allowed reserved prefixes."""
    if source_id.startswith("srs_"):
        return SRS_SOURCE_ID_RE.fullmatch(source_id) is not None
    prefixes = ALL_SOURCE_PREFIXES if allow_reserved else ACTIVE_SOURCE_PREFIXES
    return any(source_id.startswith(prefix) for prefix in prefixes) and ":" in source_id


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


# ---- Structured property models (Section 5.3) ----


class TestCaseProperties(_StrictModel):
    test_case_id: str
    requirement_id: str | None = None
    epic: str | None = None
    story: str | None = None
    module: str
    submodule: str | None = None
    feature: str
    priority: str | None = None
    severity: str | None = None
    risk: str | None = None
    component: str | None = None
    status: str | None = None
    automation_status: str | None = None
    automation_framework: str | None = None
    execution_frequency: str | None = None
    tester: str | None = None
    created_date: str | None = None
    updated_date: str | None = None
    release: str | None = None
    environment: str | None = None
    acceptance_criteria: str | None = None


class TestExecutionProperties(_StrictModel):
    execution_id: str
    testcase_id: str
    build: str | None = None
    execution_date: str | None = None
    tester: str | None = None
    environment: str | None = None
    browser: str | None = None
    os: str | None = None
    duration_seconds: int | None = None
    status: str | None = None


class DefectProperties(_StrictModel):
    defect_id: str
    linked_testcase_id: str | None = None
    linked_execution_id: str | None = None
    title: str | None = None
    severity: str | None = None
    priority: str | None = None
    module: str | None = None
    status: str | None = None
    assigned_to: str | None = None
    reported_by: str | None = None
    created_date: str | None = None
    resolved_date: str | None = None
    reported_root_cause: str | None = None
    bug_type: str | None = None
    reproducibility: str | None = None
    found_build: str | None = None
    fixed_build: str | None = None
    regression: str | None = None
    environment: str | None = None
    developer: str | None = None
    fix_version: str | None = None


class ModuleProperties(_StrictModel):
    name: str
    n_features: int = 0
    n_testcases: int = 0
    n_executions: int = 0
    n_defects: int = 0
    n_log_records: int = 0


class FeatureProperties(_StrictModel):
    module: str
    feature: str
    n_testcases: int = 0


class RequirementProperties(_StrictModel):
    requirement_id: str
    epics: list[str] = Field(default_factory=list)
    stories: list[str] = Field(default_factory=list)
    n_testcases: int = 0


class SrsRequirementProperties(_StrictModel):
    requirement_id: str
    kind: Literal["FR", "NFR", "BR"]

    @model_validator(mode="after")
    def _check_id_kind(self) -> "SrsRequirementProperties":
        if SRS_REQUIREMENT_ID_PATTERNS[self.kind].fullmatch(self.requirement_id) is None:
            raise ValueError("SRS requirement ID must match its kind")
        return self


class BuildProperties(_StrictModel):
    build_id: str
    n_executions: int = 0
    n_found: int = 0
    n_fixed: int = 0


class EnvironmentProperties(_StrictModel):
    name: str
    environment: str | None = None
    browser: str | None = None
    os: str | None = None
    n_executions: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)


class ErrorSignatureProperties(_StrictModel):
    exception_class: str
    module: str
    normalized_message: str
    n_log_records: int = 0
    n_validated: int = 0
    n_conflict: int = 0
    n_defects: int = 0
    http_status_counts: dict[str, int] = Field(default_factory=dict)


# ---- Graph & Evidence Models ----


class KGEntity(_StrictModel):
    """Canonical entity node ready for validation and LightRAG serialization."""

    entity_name: str
    entity_type: EntityType
    description: str = ""
    source_ids: list[str] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    @field_validator("entity_name")
    @classmethod
    def _non_empty_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("entity_name cannot be empty")
        return cleaned

    @field_validator("source_ids")
    @classmethod
    def _validate_source_ids(cls, values: list[str]) -> list[str]:
        for sid in values:
            if not is_valid_source_id(sid, allow_reserved=True):
                raise ValueError(f"Invalid source_id prefix: '{sid}'")
        return values


class KGRelationship(_StrictModel):
    """Directed, typed logical relationship adhering to ALLOWED_RELATIONSHIPS."""

    src_id: str
    src_type: EntityType
    rel_type: RelationshipType
    tgt_id: str
    tgt_type: EntityType
    description: str = ""
    keywords: list[str] = Field(default_factory=list)
    weight: float = 1.0
    source_ids: list[str] = Field(default_factory=list)
    file_paths: list[str] = Field(default_factory=list)
    confidence: Literal["high", "low"] = "high"

    @model_validator(mode="after")
    def _check_triple_and_endpoints(self) -> "KGRelationship":
        if self.src_id == self.tgt_id:
            raise ValueError(f"Self-loop relationship is not allowed on '{self.src_id}'")
        triple = (self.src_type, self.rel_type, self.tgt_type)
        if triple not in ALLOWED_RELATIONSHIPS:
            raise ValueError(
                f"Disallowed relationship triple: "
                f"({self.src_type.value}, {self.rel_type.value}, {self.tgt_type.value})"
            )
        if triple == (EntityType.REQUIREMENT, RelationshipType.BELONGS_TO, EntityType.MODULE):
            prefix = "Requirement "
            if not self.src_id.startswith(prefix) or not SRS_REQUIREMENT_ID_PATTERNS["FR"].fullmatch(
                self.src_id.removeprefix(prefix)
            ):
                raise ValueError("Only a canonical SRS functional requirement can belong to a module")
        for sid in self.source_ids:
            if not is_valid_source_id(sid, allow_reserved=True):
                raise ValueError(f"Invalid relationship source_id prefix: '{sid}'")
        return self


class EvidenceChunk(_StrictModel):
    """Evidence chunk stored in LightRAG chunks_vdb and text_chunks."""

    source_id: str
    file_path: str
    content: str
    chunk_order_index: int = 0
    record_kind: Literal[
        "testcase",
        "test_execution",
        "defect",
        "failure_log",
        "srs_document",
        "screenshot_ocr",
    ]
    token_count: int | None = None

    @field_validator("source_id")
    @classmethod
    def _validate_chunk_source_id(cls, value: str) -> str:
        if not (is_valid_source_id(value, allow_reserved=True) or (value.startswith("ocr_") and ":" in value)):
            raise ValueError(f"Invalid chunk source_id prefix: '{value}'")
        return value

    @field_validator("content")
    @classmethod
    def _non_empty_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("EvidenceChunk content cannot be empty")
        return value


class OcrRecord(_StrictModel):
    """Structured Pydantic model for a screenshot OCR record (evidence chunk only; no new KG entity)."""

    source_id: str
    file_path: str
    data_version: str
    bug_id: str
    execution_id: str
    test_case_id: str
    screen_name: str
    module: str
    buttons: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    menus: list[str] = Field(default_factory=list)
    dialog_boxes: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    warning_messages: list[str] = Field(default_factory=list)
    error_messages: list[str] = Field(default_factory=list)
    field_values: dict[str, str] = Field(default_factory=dict)
    captured_time: str | None = None
    user_action: str

    @field_validator("source_id")
    @classmethod
    def _validate_ocr_source_id(cls, value: str) -> str:
        if not (value.startswith("ocr_") and ":" in value):
            raise ValueError(f"Invalid OCR source_id (must start with 'ocr_<version>:'): '{value}'")
        return value


def main() -> int:
    from pydantic import ValidationError

    print("=== Ontology Self-Test ===")
    print(f"Entity types ({len(EntityType)}): {[e.value for e in EntityType]}")
    print(f"Allowed relationship triples ({len(ALLOWED_RELATIONSHIPS)}):")
    for src, rel, tgt in sorted(ALLOWED_RELATIONSHIPS, key=lambda t: (t[0].value, t[1].value, t[2].value)):
        print(f"  ({src.value}) -[{rel.value}]-> ({tgt.value})")
    print(f"Active source_id prefixes: {ACTIVE_SOURCE_PREFIXES}")
    print(f"Reserved source_id prefixes: {RESERVED_SOURCE_PREFIXES}")

    # Valid entity, relationship, and chunk
    ent = KGEntity(
        entity_name="Defect BUG-000001",
        entity_type=EntityType.DEFECT,
        description="Defect BUG-000001 is a Major Functional defect.",
        source_ids=["defects:BUG-000001"],
        file_paths=["defects.csv"],
        properties=DefectProperties(defect_id="BUG-000001", severity="Major").model_dump(),
    )
    rel = KGRelationship(
        src_id="Defect BUG-000001",
        src_type=EntityType.DEFECT,
        rel_type=RelationshipType.HAS_SIGNATURE,
        tgt_id="ErrorSignature AccessError in HR",
        tgt_type=EntityType.ERROR_SIGNATURE,
        description="Defect BUG-000001 HAS_SIGNATURE ErrorSignature AccessError in HR.",
        keywords=["HAS_SIGNATURE", "Defect", "ErrorSignature"],
        source_ids=["logs_001:record_000001"],
        file_paths=["failure_logs/logs_001.txt"],
    )
    chunk = EvidenceChunk(
        source_id="defects:BUG-000001",
        file_path="defects.csv",
        content="Defect BUG-000001\ndefect_id: BUG-000001",
        record_kind="defect",
    )
    assert is_valid_source_id("srs:doc_001", allow_reserved=True)
    assert not is_valid_source_id("srs:doc_001", allow_reserved=False)
    assert is_valid_source_id("screenshots:ocr_001", allow_reserved=True)
    assert not is_valid_source_id("screenshots:ocr_001", allow_reserved=False)

    ocr_sample = OcrRecord(
        source_id="ocr_v1:ocr_batch_001:record_000001",
        file_path="ocr_batch_001.json",
        data_version="v1",
        bug_id="BUG-001585",
        execution_id="EXEC-002249",
        test_case_id="TC-014555",
        screen_name="Inventory Dashboard",
        module="HR",
        user_action="User clicked confirm.",
    )
    ocr_chunk = EvidenceChunk(
        source_id=ocr_sample.source_id,
        file_path=ocr_sample.file_path,
        content="Screenshot OCR record ocr_v1:ocr_batch_001:record_000001 ...",
        record_kind="screenshot_ocr",
    )
    print(f"Sample OcrRecord: {ocr_sample.source_id}, chunk kind={ocr_chunk.record_kind}")

    # Negative tests: disallowed relationship triple, invalid entity type, invalid source_id
    rejected = 0
    for label, fn in (
        (
            "disallowed_triple",
            lambda: KGRelationship(
                src_id="ErrorSignature AccessError in HR",
                src_type=EntityType.ERROR_SIGNATURE,
                rel_type=RelationshipType.PART_OF,
                tgt_id="Module HR",
                tgt_type=EntityType.MODULE,
            ),
        ),
        (
            "invalid_entity_type",
            lambda: KGEntity(entity_name="FailureLog 1", entity_type="FailureLog"),  # type: ignore[arg-type]
        ),
        (
            "unknown_source_prefix",
            lambda: EvidenceChunk(
                source_id="unknown:123",
                file_path="x.txt",
                content="abc",
                record_kind="defect",
            ),
        ),
    ):
        try:
            fn()
        except ValidationError:
            rejected += 1
            print(f"Correctly rejected {label}")

    assert rejected == 3
    print(f"Sample valid entity={ent.entity_name}, rel={rel.rel_type.value}, chunk={chunk.source_id}")
    print("=== ONTOLOGY SELF-TEST PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
