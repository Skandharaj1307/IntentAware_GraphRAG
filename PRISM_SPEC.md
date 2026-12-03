# PRISM — Schema-Guided Knowledge Graph Construction with LightRAG

Specification for the coding agent. Read the whole document before doing anything.
Section 15 says what to do first.

---

## 0. Rules for the agent

1. Work on **one file at a time**. After each file: explain it, show a real test run, list errors or limits, then **stop and wait for my confirmation**.
2. **Never guess** column names, log formats, or LightRAG APIs. Inspect the data and the installed package first.
3. Never invent entities, relationships, numbers or descriptions. Missing data means nothing is created.
4. Every number in a description must be **counted from the parsed data**.
5. Do not run full-dataset ingestion. Stop after the 500-record pilot (Section 13).
6. If a required service (Neo4j) is unreachable, **stop and report**. Do not switch storage backends silently.
7. Do not modify the original dataset. It is used by an existing Vanilla RAG baseline.
8. Do not modify LightRAG source code or patch it.
9. On Windows, the virtual environment was created with `uv` and has no pip. Use `uv pip install ...` and `uv run python ...`, never bare `pip`.

---

## 1. Objective and architectural constraints

Build a GraphRAG pipeline for an Odoo ERP test-management dataset using **LightRAG's native** indexing, storage, keyword extraction, retrieval, context assembly and answer generation.

Customize only: data parsing, deterministic entity extraction, entity resolution, relationship construction, description generation, validation, and knowledge-graph preparation.

Forbidden:

- Custom retriever, custom vector search, custom reranking
- Custom graph engine, custom traversal, custom Cypher-based retrieval
- LLM-based extraction or summarization of structured CSV data
- Writing nodes directly into Neo4j with Cypher (Cypher is allowed for **inspection only**)
- Qdrant (its executable is blocked by Windows Device Guard)

---

## 2. Environment and stack

| Item | Value |
|---|---|
| Python | 3.12, virtual environment `.venv` managed with `uv` |
| LightRAG | `lightrag-hku` (verify installed version and API) |
| Graph storage | `Neo4JStorage` (Neo4j Desktop, local, Community edition = one database, use the default `neo4j`) |
| Vector storage | `NanoVectorDBStorage` |
| KV storage | `JsonKVStorage` |
| Doc status storage | `JsonDocStatusStorage` |
| Embedding model | `BAAI/bge-m3` via sentence-transformers, **1024 dimensions** |
| LLM | Ollama on a remote host (Kaggle), configured by `.env`. **Not used during structured ingestion.** |
| Libraries | pandas, numpy, regex, pydantic, python-dotenv, tqdm, psutil |
| Machine | Windows, 16 GB RAM, RTX 4050 Laptop GPU with 6 GB VRAM |

Verify these storage class names against the installed version before use.

All LightRAG state persists under `WORKING_DIR`, except Neo4j.

---

## 3. Configuration (`.env`)

All settings come from `.env`. Never hardcode credentials, endpoints or absolute dataset paths. Use `pathlib`.
LightRAG does not automatically read every variable below; read them with python-dotenv and pass them explicitly.

```
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIM=1024
EMBEDDING_MAX_SEQ_LEN=512
EMBEDDING_BATCH_SIZE=8
EMBEDDING_DEVICE=cuda
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
NEO4J_DATABASE=neo4j
OLLAMA_HOST=
OLLAMA_MODEL=
WORKING_DIR=./rag_storage
LIGHTRAG_WORKSPACE=prism
COSINE_BETTER_THAN_THRESHOLD=0.2
DATASET_DIR=./dataset
PROCESSED_DIR=./processed
DESCRIPTION_FREE_TEXT_MAX_CHARS=200
PILOT_SEED_COUNT=500
PILOT_RANDOM_SEED=42
```

---

## 4. Verified facts about the data

These were measured by profiling the real files. Treat them as ground truth, and re-verify cheaply when you parse.

### 4.1 Sources

| Source | Records |
|---|---:|
| testcases.csv | 20,000 |
| test_execution.csv | 20,000 |
| defects.csv | 10,000 |
| logs_001.txt ... logs_010.txt (in `dataset/unstructured/failure_logs`) | 15,000 |

SRS documents and screenshot JSON are **not** part of this phase. Do not implement them.

### 4.2 Failure log format

Records are separated by a line of 70 `=` characters. Each record looks like this:

```
======================================================================
Bug ID: BUG-007637 | Execution ID: EXEC-002580 | Test Case ID: TC-016499
Timestamp: 2023-03-07T17:31:09
Module: Documents
User Action: <free text>
----------------------------------------------------------------------
Python Traceback:
Traceback (most recent call last):
  File "...", line 148, in action_confirm
    ...
odoo.exceptions.AccessError: Access Denied: You do not have the required permissions.

Database Error:
ERROR: duplicate key value violates unique constraint "documents_unique_id"
DETAIL: Key (name)=(Test_Record_001) already exists.

HTTP Status: 400

Server Log:
INFO  documents - ... Session ID: <uuid>

Exception: AccessError
Resolution Hint: <free text>
======================================================================
```

The file may contain empty blocks between separators. Skip any block without a Bug ID.
Confirm the format with me on the real files before writing the parser.

### 4.3 Measured log statistics

| Measure | Result | Consequence |
|---|---|---|
| Records | 15,000 | |
| Distinct exception classes | 1 (`AccessError`) | Exception text alone cannot identify an ErrorSignature |
| Distinct normalized error messages | 1 | same |
| Distinct modules | 20 | The only discriminating field |
| Distinct DB constraints | 20 | Always `<module>_unique_id`, adds nothing beyond module |
| Distinct HTTP statuses | 6 (400, 403, 404, 500, 502, 503), evenly spread | Property only |
| Distinct User Action / Resolution Hint | about 4,300 each | Templated free text, unrelated to the error. Chunk text only. |
| Token length of a raw record | median 312, max 331 | 512 tokens is sufficient. Do not raise it. |
| Distinct Bug IDs | 7,748 | |
| Bug IDs in more than one log record | 4,438 | Each is tied to **different** executions and test cases across records |
| Distinct (bug, execution, test case) triples | 15,000 | |

Consequences:

- At least 7,252 of 15,000 log records (about 48%) **must conflict** with a CSV that links each defect to one execution. Conflict handling (Section 10) is central, not an edge case.
- Timestamps are unreliable (examples dated 1983). Never use them for ordering or for build timing.
- HTTP status looks random relative to the error. Keep it as a property in the chunk. Never link it to a signature.
- User Action and Resolution Hint appear unrelated to the error. Keep them in the chunk. Never present a Resolution Hint as a confirmed fix or as a resolution of the defect.

---

## 5. Fixed ontology

Use **exactly** these nine entity types. Do not add, remove or rename without my explicit approval.

| Entity type | Meaning |
|---|---|
| TestCase | A test case |
| TestExecution | One execution of a test case |
| Defect | A reported defect |
| ErrorSignature | A normalized recurring technical error **within a module** (Section 6.2) |
| Module | An Odoo ERP module |
| Feature | Functionality within a module |
| Requirement | A software requirement |
| Build | A software build |
| Environment | Execution environment, including browser and OS when available |

These are LightRAG `entity_type` values, not necessarily physical Neo4j labels. Do not alter LightRAG's Neo4j storage to force labels.

### 5.1 FailureLog is not an entity

Each failure log record becomes an **evidence chunk** (Section 8). It is connected to entities and relationships only through `source_id`.

### 5.2 Fixed relationships

Use only these. Do not add others.

| Source | Relationship | Target |
|---|---|---|
| Requirement | COVERED_BY | TestCase |
| TestCase | BELONGS_TO | Module |
| TestCase | BELONGS_TO | Feature |
| Feature | PART_OF | Module |
| TestExecution | EXECUTES | TestCase |
| TestExecution | RAN_ON | Environment |
| TestExecution | USES_BUILD | Build |
| Defect | FOUND_IN_EXECUTION | TestExecution |
| Defect | FOUND_IN_BUILD | Build |
| Defect | FIXED_IN_BUILD | Build |
| Defect | HAS_SIGNATURE | ErrorSignature |

There is deliberately **no** ErrorSignature-to-Module relationship. The module is part of the signature's name and description.

Keep the logical direction in the intermediate graph. When converting to LightRAG's custom KG format, state direction and relationship type explicitly in the relationship `description` and `keywords`. Inspect the installed implementation to learn whether LightRAG keeps directed, separately typed parallel edges between the same pair. If it does not, consolidate descriptions into one relationship per pair.

### 5.3 Attributes that must stay properties (never entities)

Status, severity, priority, execution duration, dates and timestamps, regression flag, HTTP status, automation framework, exception class, database constraint, epic ID, story ID, release, browser, operating system (browser and OS contribute to the Environment name), submodule, component, tester, developer.

Keep structured values in Pydantic models. LightRAG's custom KG insert does not reliably persist arbitrary properties, so **anything that must be searchable must be written into a description or an evidence chunk** (Section 7).

---

## 6. Canonical identity

Entity names are LightRAG's unique identities. Renaming later breaks the link between the vector index and the graph, so settle naming now.

### 6.1 Naming rules

```
TestCase TC-000001
TestExecution EXEC-000001
Defect BUG-000001
Requirement REQ-1924
Module Sales
Feature Sales / Order Confirmation
Build B-5521
Environment QA / Chrome / Windows
ErrorSignature AccessError in Sales
```

Examples show format only. Use real values.

1. Normalize case and whitespace deterministically. Preserve original identifiers in evidence.
2. Scope every Feature by Module (`Module / Feature`) so same-named features never merge.
3. Build the Environment name from the available environment, browser and OS values. Do not invent missing parts.
4. Never merge builds that merely look similar.
5. No LLM-based entity resolution. All normalization is deterministic.
6. Every reference to an entity, as a source or target, must use the identical canonical name.

### 6.2 ErrorSignature rule (decided)

One ErrorSignature entity per distinct pair **(exception class, module)** found in the failure logs.

```
ErrorSignature {ExceptionClass} in {Module}
e.g. ErrorSignature AccessError in HR
```

- `ExceptionClass` is parsed from the log (the `Exception:` line, cross-checked with the final traceback line). `Module` is parsed from the log's `Module:` line, normalized the same way as Module entities.
- Do not hardcode `AccessError`. The rule must also work if other exception classes appear.
- Normalize the message by removing UUIDs, session IDs, timestamps, record keys such as `Test_Record_001`, and traceback line numbers. Keep the exception class and the module.
- The measured data should yield **20 signatures**. If the count differs, report it and stop.
- A signature entity is created from **all** parsed logs for that pair (so its counts are complete), but a `Defect -> HAS_SIGNATURE` relationship is created **only** from log records that pass validation (Section 10).
- An observed error is never described as a confirmed root cause.

---

## 7. Descriptions — how every entity gets its text

This is the most important section. LightRAG finds entities by vector search over their **descriptions**, so a field that is not in the description is invisible to retrieval.

### 7.1 Principles

1. Descriptions are generated by **deterministic code templates**. No LLM.
2. Every description starts with the entity type and name, e.g. `Defect BUG-000001 ...`, `Module HR ...`.
3. One to three sentences, normally under about 600 characters (up to about 800 characters for `TestCase` descriptions due to the 450-character `acceptance_criteria` cap). Short descriptions embed cleanly and fit LightRAG's answer context.
4. Every number is counted from parsed data. If a value is missing or cannot be computed, **omit that sentence**. Never write a placeholder or a guess.
5. Use the word "observed" for log-derived facts. Never write "caused by" or "fixed by" unless a CSV field states it.
6. Free-text fields (titles, descriptions, comments, hints) are truncated to `DESCRIPTION_FREE_TEXT_MAX_CHARS` (200) at a word boundary with an ellipsis, except `testcases.title_or_summary` (`acceptance_criteria`), which uses a per-field cap of 450 characters. The full text lives in the evidence chunk.
7. Same input always produces byte-identical output. No timestamps, no randomness.

### 7.2 Two classes of entity

| Class | Entity types | Description is built from |
|---|---|---|
| **Row entities**, each is one CSV record | TestCase, TestExecution, Defect | That record's own fields |
| **Shared entities**, one entity referenced by many records | Module, Feature, Requirement, Build, Environment, ErrorSignature | An **aggregate** over all records referencing it |

Shared entities need the complete entity registry first (Section 11), because their description needs final totals. A description is written **once**, from the totals, never once per record.

### 7.3 Column map (required before any template runs)

Templates use **logical field names**. Real CSV column names must not be guessed.

After inspecting the real headers and sample rows, create `config/column_map.yaml` mapping every logical field to its actual column, or to `null` if that column does not exist. Show me the mapping for confirmation before using it. Example shape:

```yaml
testcases:
  id: <column>
  requirement_id: <column>
  module: <column>
  feature: <column>
  title: <column>
defects:
  id: <column>
  linked_execution_id: <column>
  linked_testcase_id: <column>
  severity: <column>
  found_build: <column>
  fixed_build: <column>
  regression: <column>
test_execution:
  id: <column>
  testcase_id: <column>
  build: <column>
  environment: <column>
  browser: <column>
  os: <column>
  status: <column>
```

A template sentence whose fields are all `null` or empty is dropped.

### 7.4 Templates

Curly braces are logical fields or computed counts. The sentences below are the target shape. Adjust wording after inspecting real data, but keep the structure.

**Row entities**

TestCase:
```
TestCase {id} is a test case for {module} / {feature}. Priority: {priority}. It verifies: {title_or_summary}.
It covers requirement {requirement_id}. Automation framework: {automation_framework}.
```

TestExecution:
```
TestExecution {id} executed test case {testcase_id} on build {build} in environment {environment_name}.
Status: {status}. Duration: {duration}. Executed on {execution_date} by {tester}.
```

Defect:
```
Defect {id} is a {severity} {bug_type} defect with {priority} priority. Title: {title_truncated}.
It was found in execution {execution_id} and build {found_build}, and fixed in build {fixed_build}.
Regression: {regression}. Reported root cause: {reported_root_cause}.
```

Include only the sentences whose fields exist. "Reported root cause" is the CSV's own field, quoted as reported, not as a conclusion.

**Shared entities (aggregates)**

Module:
```
Module {name} is an Odoo ERP module. The dataset records {n_features} features, {n_testcases} test cases,
{n_executions} test executions and {n_defects} defects for it, and {n_log_records} failure log records mention it.
```

Feature:
```
Feature {module} / {feature} is functionality within the {module} module, covered by {n_testcases} test cases.
```

Requirement:
```
Requirement {id} is covered by {n_testcases} test cases. Epic: {epic}. Story: {story}.
```

Build:
```
Build {id} was used by {n_executions} test executions. {n_found} defects were found in it and
{n_fixed} defects were fixed in it. Release: {release}.
```

Environment:
```
Environment {name} was used by {n_executions} test executions. Status breakdown: {status_counts}.
```

ErrorSignature:
```
ErrorSignature {exception_class} in {module} groups {n_log_records} failure log records for the {module} module
that report: "{normalized_message}". {n_validated} of these records agree with the CSV defect, execution and
test-case links and {n_conflict} conflict with them. {n_defects} defects are linked to this signature through
validated records. HTTP statuses observed: {http_status_counts}. This is an observed error, not a confirmed root cause.
```

### 7.5 Worked examples (illustrative, compute the real values)

Module HR. Only 771 comes from profiling. The braces must be computed from the CSVs:
```
Module HR is an Odoo ERP module. The dataset records {n_features} features, {n_testcases} test cases,
{n_executions} test executions and {n_defects} defects for it, and 771 failure log records mention it.
```

ErrorSignature AccessError in HR:
```
ErrorSignature AccessError in HR groups 771 failure log records for the HR module that report:
"Access Denied: You do not have the required permissions". {n_validated} of these records agree with the CSV
links and {n_conflict} conflict with them. HTTP statuses observed: 400: {n}, 403: {n}, 404: {n}, 500: {n}, 502: {n}, 503: {n}.
This is an observed error, not a confirmed root cause.
```

### 7.6 Where each kind of information lives

| Layer | Content | Embedded? | Purpose |
|---|---|---|---|
| Entity `description` | Short deterministic summary (this section) | Yes, in the entity vector index | Finds the node in vector search |
| Evidence chunk | Full original record (Section 8) | Yes, in the chunk vector index | Supplies quotable evidence |
| Pydantic properties | Structured values | No | Validation and building descriptions |

### 7.7 Description checks (run in the validator)

- Description is non-empty and starts with the entity type and name.
- No unresolved `{...}` placeholder and no `None`, `nan` or empty value appears in the text.
- Count claims equal the registry counts (recompute and compare).
- Length under the limit. Report, do not silently truncate.

---

## 8. Evidence chunks

Every parsed CSV record and every failure log record becomes a chunk.

### 8.1 Source IDs

Stable and unique:

```
defects:BUG-000001
testcases:TC-000001
test_execution:EXEC-000001
logs_001:record_000001
```

Every entity and relationship `source_id` must resolve to an existing chunk. LightRAG joins multiple source IDs in its own way. Inspect the installed version for the separator and mapping behavior.

### 8.2 CSV chunk

A readable rendering of the complete row (`column: value` lines), headed by one line stating the record type and ID.

### 8.3 Log chunk

BGE-M3 embeds the whole chunk, and the logs are very uniform, so put the discriminating facts **first**, then the original record:

```
Failure log {log_source_id} for {bug_id} (execution {execution_id}, test case {testcase_id}), module {module}.
User action: {user_action}
Exception: {exception_class}: {normalized_message}. HTTP status: {http_status}.
ID check against CSV: {MATCHED | CONFLICT: <reason>}
---
<complete original record, unmodified>
```

Use the log `Module:` field and the other fields exactly as parsed. The "ID check" line comes from the validator, and a conflicting record must say so. Never present a conflicting association as fact.

Chunk dictionary:

```json
{
  "content": "...",
  "source_id": "logs_001:record_000001",
  "file_path": "logs_001.txt",
  "chunk_order_index": 0
}
```

Verify the exact accepted fields in the installed `insert_custom_kg`.

### 8.4 Token limit

Raw records are at most 331 tokens, and the header adds roughly 60 to 80, so chunks should stay under 512. The agent must count tokens with the BGE-M3 tokenizer for every chunk and report any chunk over `EMBEDDING_MAX_SEQ_LEN`. Do not silently truncate. Also check whether LightRAG truncates or re-chunks custom KG chunks on its own, using its embedding function's `max_token_size`.

---

## 9. Embedding and storage in NanoVectorDB

### 9.1 Flow

```
description text / chunk text
   -> embedding function (BGE-M3, local GPU)
   -> 1024-dim float32 vector, L2-normalized
   -> NanoVectorDBStorage (one index per kind: entities, relationships, chunks)
   -> persisted as JSON files in WORKING_DIR
```

LightRAG calls the embedding function itself during custom KG insertion. You do not embed or write vectors manually.

### 9.2 Embedding function requirements

- Load `SentenceTransformer("BAAI/bge-m3")` **once** at module level and reuse it.
- `device=EMBEDDING_DEVICE`, . FP16 on CUDA, with fallback if unsupported, print clear msg if GPU/cuda not available.
- `max_seq_length = EMBEDDING_MAX_SEQ_LEN` (512).
- `normalize_embeddings=True`. Disable gradients (`torch.inference_mode()`).
- Batch size `EMBEDDING_BATCH_SIZE`, default 8 (6 GB VRAM). Bound concurrency, and make sure no unbounded parallel embedding requests are possible.
- Run the blocking encode off the event loop (`asyncio.to_thread`).
- Return a **float32 numpy array of shape (n, 1024)**.
- Wrap it as `EmbeddingFunc(embedding_dim=1024, max_token_size=512, func=..., model_name="bge-m3")`. Verify the constructor in the installed version. Setting `model_name` keeps vector data tied to the model.
- Before indexing, assert the output dimension equals 1024.

### 9.3 What LightRAG stores (verify each point in the installed version)

LightRAG keeps three vector indexes:

| Index | Embedded text (verify) | Stored with each vector |
|---|---|---|
| Entities | entity name plus its description | entity name, source IDs, and metadata fields |
| Relationships | keywords, source and target names, description | `src_id`, `tgt_id`, source IDs, and metadata |
| Chunks | chunk content | `full_doc_id`, source references, and metadata |

The stored name or IDs are the **payload that points back to the graph node**: a vector search returns the entity name, and LightRAG then loads that node and its neighbours from Neo4j. Entity names must therefore match exactly between the vector index and the graph.

NanoVectorDB persists as JSON files per index under `WORKING_DIR` (file names such as `vdb_entities.json`, `vdb_relationships.json`, `vdb_chunks.json`; verify). Verify whether vectors are saved as float32 or another type, and do not assume FP16 inference means FP16 storage.

Embedding may be **deferred** until LightRAG's flush (`index_done_callback`, or `finalize_storages`) rather than happening at insert time, and queries see only flushed data. Always initialize storage before use (`initialize_storages()`, plus pipeline status initialization if the version requires it), and always flush and finalize at the end of every batch and at shutdown. Confirm the lifecycle by reading the installed code.

### 9.4 Vector storage settings

- Pass `vector_db_storage_cls_kwargs={"cosine_better_than_threshold": COSINE_BETTER_THAN_THRESHOLD}`. Start at 0.2 and tune against my benchmark questions.
- Use `LIGHTRAG_WORKSPACE` so that benchmark runs stay separate from the main graph.
- A run must use **one** embedding model and dimension for both insertion and querying. If either changes, rebuild all vector storage from scratch.

### 9.5 Verification after the pilot (no custom retriever)

1. The count of records in each vector JSON equals the number of entities, relationships and chunks LightRAG reports inserting.
2. Every stored vector has 1024 dimensions.
3. Three sampled entities: confirm the stored name equals a node name in Neo4j.
4. Lookup test with the native API only: for three known entities, run `rag.aquery` with context-only output (`QueryParam(only_need_context=True)`, verify the parameter name) using that entity's description, and confirm the entity appears in the returned context.
5. Report index file sizes, process RAM and GPU memory, embedding throughput, and a projection of RAM and disk for the full 65,000-record load.

---

## 10. Validation and conflicting evidence

CSV records are authoritative for structured relationships. The original data is never changed.

### 10.1 Checks

- Primary key uniqueness; foreign key existence
- Execution-to-test-case consistency; defect-to-execution; defect-to-test-case
- **Failure log (bug, execution, test case) triple against the CSV link for that bug**
- **Failure log module against the module the CSV gives for the linked test case**
- Entity uniqueness; relationship endpoints exist; evidence references exist
- Only allowed entity and relationship types

### 10.2 When a log conflicts with the CSV

1. Keep the complete original log as a chunk, with the header line `ID check: CONFLICT: <reason>`.
2. Never overwrite or alter an authoritative CSV relationship.
3. Write the conflict to `processed/validation_report.csv`.
4. Mark the association low-confidence in the intermediate records.
5. **Do not create `Defect -> HAS_SIGNATURE`** from that record.
6. Count it in the ErrorSignature description as a conflicting record.

A record that fully agrees produces the `HAS_SIGNATURE` link (one per defect and signature, deduplicated), and its chunk header says `ID check: MATCHED`.

LightRAG does not filter low-confidence data during retrieval, so conflicting content must be labeled in the text itself.

### 10.3 Report format

`processed/validation_report.csv`:

```
source_file, source_id, record_id, validation_type, field, observed_value, expected_value, confidence, resolution
```

Also print summary counts: total log records, matched, conflicting by type, missing references.

---

## 11. Custom KG construction and ingestion

Use only the supported custom KG structure and `await rag.ainsert_custom_kg(custom_kg)` (or the sync form):

```python
custom_kg = {"chunks": [], "entities": [], "relationships": []}
```

Entity dictionary: `entity_name`, `entity_type`, `description`, `source_id`, plus `file_path` where supported.
Relationship dictionary: `src_id`, `tgt_id`, `description`, `keywords`, `weight`, `source_id`, plus `file_path` where supported.

Before writing code, inspect the installed LightRAG for: function signatures, required and optional fields, source ID mapping, entity and relationship upsert (merge or overwrite) behavior, storage initialization and finalization, `QueryParam` fields, and storage class names. Do not copy APIs from outdated tutorials.

`weight` follows the installed implementation's meaning. It is not a confidence score.

### 11.1 Order of work

1. Parse all sources.
2. Build the canonical **entity registry** (deduplicate, scope Features by Module).
3. Run validation.
4. Calculate all aggregates (counts, ErrorSignature counts, matched and conflict counts).
5. Generate all descriptions and chunks (Section 7 and 8).
6. Persist `processed/*.jsonl`.
7. Insert in batches.

### 11.2 Batches and resume

Do not assume repeated insertion of the same entity merges descriptions correctly. Because shared entities get their complete description before batching, make sure each shared entity and relationship is inserted **with its final, complete description and evidence list**, or verify how the installed version merges.

Maintain `processed/ingestion_manifest.json` with: batch ID, source record IDs, status, dataset fingerprint, configuration fingerprint, completion timestamp, error details. Mark a batch complete only after insertion **and** persistence (flush) succeed. Resume without silently losing or duplicating data. Do not claim exactly-once ingestion unless verified.

### 11.3 Resource limits

16 GB RAM. Avoid duplicate in-memory copies of the dataset and unbounded concurrent embedding. Log RAM, GPU memory and timing per batch.

---

## 12. Retrieval

Use only LightRAG's native query API:

```python
from lightrag import QueryParam
result = await rag.aquery(question, param=QueryParam(mode="mix"))
```

Support `naive`, `local`, `global`, `hybrid`, `mix`. Default `mix`. Make parameters configurable and verify them against the installed version.

The Ollama LLM is needed only for query-time keyword extraction and answer generation, and it is optional until the pilot is inspected. LightRAG still requires an `llm_model_func` at construction; supply the Ollama function but make **no** LLM calls during structured ingestion.

Exact numerical aggregation (counts, "how many") is not guaranteed by native retrieval. Do not add SQL or custom aggregation to compensate.

---

## 13. Pilot (first milestone)

Do not ingest the full dataset.

### 13.1 Selection

Reproducible and integrity-preserving. Do **not** take the first 500 rows of each file.

1. With `PILOT_RANDOM_SEED`, randomly sample `PILOT_SEED_COUNT` defects.
2. Add their linked executions, test cases, requirements, builds, environments and modules (the relationship closure).
3. Add the failure log records that reference the selected defects, including conflicting ones.
4. Report the seed count and the number of added supporting records.

### 13.2 Required report

- Parsed record counts per source
- Unique entities per entity type; relationships per relationship type
- Evidence chunk count; duplicate entity count
- Validation mismatch count (by type); missing reference count
- Unique ErrorSignature count
- Three example entity descriptions per entity class (row and shared) and three relationship descriptions
- Chunks over the token limit (should be zero)
- Median and max length (characters) of generated `TestCase` descriptions, plus context size returned by a typical `mix` query
- Ingestion duration; NanoVectorDB file sizes; Neo4j node and relationship counts
- Section 9.5 verification results

### 13.3 Outputs

```
processed/entities.jsonl
processed/relationships.jsonl
processed/chunks.jsonl
processed/validation_report.csv
processed/ingestion_manifest.json
```

**Stop after the pilot.** I will inspect Neo4j and the NanoVectorDB files before any full-scale run. Do not proceed without my explicit approval.

---

## 14. Implementation sequence

Implement in this order, one file at a time (Section 0).

| # | File | Responsibility |
|---|---|---|
| 1 | `scripts/check_environment.py` | Verify Python/venv, CUDA, BGE-M3 (1024), LightRAG version and API, Neo4j connectivity, NanoVectorDB, env vars, dataset paths |
| 2 | `src/ingestion/csv_parser.py` | Load the three CSVs, apply `config/column_map.yaml` |
| 3 | `src/ingestion/log_parser.py` | Parse the 15,000 log records and normalize |
| 4 | `src/knowledge_graph/ontology.py` | Pydantic models, allowed entity and relationship types |
| 5 | `src/knowledge_graph/entity_registry.py` | Canonical names, deduplication, aggregates |
| 6 | `src/knowledge_graph/structured_extractor.py` | Entities, relationships, **descriptions** (Section 7), chunks |
| 7 | `src/knowledge_graph/validator.py` | Section 10 checks and report |
| 8 | `src/knowledge_graph/kg_builder.py` | Assemble `custom_kg`, write `processed/*.jsonl` |
| 9 | `src/rag/indexer.py` | LightRAG init, embedding function (Section 9), batched insert, manifest, resume |
| 10 | `src/rag/query.py` | Native `aquery` wrapper, all modes |

Already existing: `log_stats.py`, which profiles the logs. Keep it as a utility under `scripts/`.

For each file: state its responsibility, inputs and outputs, important design decisions; implement the complete file; give the test command; show **actual** test results; list errors or limits; stop and wait.

---

## 15. First action

Do only this, then stop and report:

1. Inspect the project directory and the active virtual environment.
2. Report: Python version, installed LightRAG version and the signatures listed in Section 11, PyTorch and CUDA status, free GPU memory, Neo4j connectivity (stop and report if it fails), NanoVectorDB availability, `.env` variables present, and dataset filenames.
3. Show the header row and 3 sample rows from `testcases.csv`, `test_execution.csv` and `defects.csv`, and 3 sample log records, and ask me to confirm them.
4. Propose `config/column_map.yaml` (Section 7.3) for my approval.

Do not start parsing or ingestion until I confirm.


## Amendments (Phase 3)

- New entity types: `BusinessProcess`, `BusinessObject` (11 entity types in total).
- `Requirement` also covers SRS items. Kinds: functional (FR), non-functional (NFR), business rule (BR). The kind is stated in the name and the description. AC items and Appendix A scenarios are chunks only, not entities.
- New relationship uses (the relationship set is otherwise unchanged):

| Source | Relationship | Target | Created from |
|---|---|---|---|
| Requirement | BELONGS_TO | Module | FR only, through the module map (R4) |
| Requirement | SUPPORTS | BusinessProcess | Process map (R5) |
| Module | PARTICIPATES_IN | BusinessProcess | Process map (R5) |
| Requirement | INVOLVES | BusinessObject | Approved object links (R6) |
