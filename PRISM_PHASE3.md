
# PRISM Phase 3 — SRS ingestion, BusinessProcess/BusinessObject extension, Kaggle LLM endpoint

Companion to `PRISM_SPEC.md`. Every rule in `PRISM_SPEC.md` still applies unless amended in Section R2.
The user gives one prompt per stage ("Read PRISM_SPEC.md and PRISM_PHASE3.md. Do Stage N only."). Do that stage only, then stop.

---

## Common rules (apply to every stage)

1. One file at a time. After each file: say what it does, show a real test run, list errors and limits, then stop and wait for my confirmation.
2. Never guess column names, file formats, LightRAG APIs or numbers. Inspect first. Every number in a description or report is counted from data.
3. Never modify, drop, clear or re-ingest `prism_qa` (the main workspace), its storage files, or its Neo4j data before Stage 8 and my explicit approval. Never touch `processed/entities.jsonl`, `relationships.jsonl`, `chunks.jsonl`, `validation_report.csv`, `ingestion_manifest.json`, or any `ocr_*` file.
4. All new output files use the `srs_` prefix. Changes to existing source files are purely additive (new functions, or new optional parameters whose default equals current behavior).
5. Data enters the graph only through `ainsert_custom_kg` (or `insert_custom_kg`). No Cypher writes, no direct storage writes, no `rag.ainsert(text)`.
6. The LLM is never used for CSV, log or OCR ingestion, and never writes to the graph directly. All LLM calls go through `src/llm/endpoint.py` (Stage 1).
7. On Windows the project uses `uv` and the virtual environment has no pip. Use `uv run python ...` and the project's existing `uv` method for dependencies. Tell me every new package you add.
8. Whenever a name, mapping or list needs my judgment, write it to a file under `config/`, show it, and wait. Do not use it before I confirm.
9. Missing information means no node and no edge. Reliability matters more than coverage.

---

## Reference

### R1. SRS facts (verified by reading the PDF)

- Path from `.env` `SRS_PATH`. 60 pages with a text layer. Page 1 is the cover, pages 2 is document control, **pages 3 to 8 are a table of contents** (skip them or every ID is duplicated). Every page repeats a header (`Odoo ERP System — Software Requirements Specification`) and a footer line (`Controlled baseline • Version 1.0 • 11 October 2026 Page N`): strip both.
- IDs and expected counts: functional requirements `FR-<AREA>-NNN` = 115 (COM 15, CRM 6, SAL 6, PUR 6, INV 6, MFG 6, ACC 6, POS 6, HR 3, PAY 3, HD 6, PRJ 5, MNT 6, SUB 6, RNT 6, WEB 6, DOC 6, QLT 6, STD 5); `NFR-001..020`; `BR-001..020`; `AC-001..018`; Appendix A scenarios `A-01..A-15`.
- Appendix B ("Requirements Coverage Index") lists these ID ranges. The parser must verify its counts against it and stop on any mismatch.
- Each FR block: heading `FR-XXX-NNN — <title>`, then `Requirement:`, `Rationale:`, `Preconditions:`, `Main flow:`, `Exception handling:`, `Acceptance evidence:`. The Main flow and Exception handling text is near-identical boilerplate (one variant in section 4, another in chapters 5 to 21).
- NFR, BR, AC and Appendix A are tables (ID, name, text). Section 30.1 holds the traceability table (Requirement family, Primary process, Verification evidence). Section 3 holds the ten processes (3.1 to 3.10) as prose. Each chapter 5 to 21 has `Purpose and scope` and `Principal business records`. Section 32 is the glossary.
- Chapters combine modules: "HR and Payroll", "Website and eCommerce", "Documents and Knowledge".

### R2. Approved ontology amendments (nothing else is approved)

Amend `PRISM_SPEC.md` by appending an "Amendments (Phase 3)" section that records exactly this, and change no other text.

- New entity types: `BusinessProcess`, `BusinessObject` (11 entity types in total).
- `Requirement` also covers SRS items. Kinds: functional (FR), non-functional (NFR), business rule (BR). The kind is stated in the name and the description. AC items and Appendix A scenarios are chunks only, not entities.
- New relationship uses (the relationship set is otherwise unchanged):

| Source | Relationship | Target | Created from |
|---|---|---|---|
| Requirement | BELONGS_TO | Module | FR only, through the module map (R4) |
| Requirement | SUPPORTS | BusinessProcess | Process map (R5) |
| Module | PARTICIPATES_IN | BusinessProcess | Process map (R5) |
| Requirement | INVOLVES | BusinessObject | Approved object links (R6) |

### R3. Names and identity

```
Requirement FR-CRM-001        Requirement NFR-007        Requirement BR-017
BusinessProcess Lead-to-cash  BusinessObject Invoice
```

Existing entity names (Module, etc.) must be resolved exactly against `processed/entities.jsonl`. Stop if a mapped name does not exist. Never invent a Module.

### R4. FR to Module map (proposed; written to `config/srs_module_map.yaml`; I confirm it)

CRM→CRM, SAL→Sales, PUR→Purchase, INV→Inventory, MFG→Manufacturing, ACC→Accounting, POS→POS, HR→HR, PAY→Payroll, HD→Helpdesk, PRJ→Project, MNT→Maintenance, SUB→Subscriptions, RNT→Rental, QLT→Quality, STD→Studio. COM, NFR and BR have no module.
The WEB chapter is mapped per requirement: 001→Website, 002→eCommerce, 003→eCommerce, 004→eCommerce, 005→eCommerce, 006→Website.
The DOC chapter is mapped per requirement: 001→Documents, 002→Documents, 003→Documents, 004→Knowledge, 005→Knowledge, 006→Documents.

### R5. Process map (proposed; written to `config/srs_process_map.yaml`; I confirm it)

- The ten processes are the section 3 entries: Lead-to-cash, Procure-to-pay, Inventory movement, Plan-to-produce, Record-to-report, Hire-to-pay, Case-to-resolution, Plan-to-maintain, Recurring service and rental, Publish and manage content. Store each one's section 3 text verbatim.
- Links come only from table 30.1. Its labels differ from section 3, so each entry carries `basis: stated | interpreted`:

```
CRM, Sales                                  -> Lead-to-cash                         (stated)
Purchase                                    -> Procure-to-pay                       (interpreted: "Procure-to-pay and stock")
Inventory                                   -> Procure-to-pay, Inventory movement   (interpreted: same row)
Manufacturing, Quality                      -> Plan-to-produce                      (stated)
Accounting                                  -> Record-to-report                     (stated)
HR, Payroll                                 -> Hire-to-pay                          (stated)
Helpdesk                                    -> Case-to-resolution                   (interpreted: "Service delivery")
Maintenance                                 -> Plan-to-maintain                     (interpreted: "Service delivery")
Subscriptions, Rental                       -> Recurring service and rental         (stated)
Website, eCommerce, Documents, Knowledge    -> Publish and manage content           (interpreted: "Content and administration")
NOT STATED in the SRS, leave empty and list them in the file: POS, Project, Studio, FR-COM, all NFR, all BR
```

- Module PARTICIPATES_IN edges follow this map. Requirement SUPPORTS edges follow the requirement's module through the same map. Interpreted links must say "interpretation of SRS table 30.1" in the relationship description.

### R6. Business object vocabulary (written to `config/srs_business_objects.yaml`; I confirm it)

- Draft from every chapter's `Principal business records` line. Parse them, do not retype.
- Include only record types with their own identity or lifecycle (Lead, Opportunity, Quotation, Sales order, Invoice, Credit note, Payment, Purchase order, Supplier bill, Manufacturing order, Payslip, Ticket, Subscription, Rental order, Equipment...). Exclude field-like or state-like items (probability, expected revenue, priority, source, lost reason, payment state, publication state, cancellation reason, start/end date, reservation period...). Merge duplicates across chapters. Show me the excluded items with reasons.
- Entry fields: canonical name, aliases (lower-case, singular and plural), chapters, `ambiguous: true|false`. Generic aliases (order, request, document, record, payment, product, stage, route) are `ambiguous: true`.
- Link rule for `Requirement INVOLVES BusinessObject`:
  1. Deterministic: auto-accept when the canonical name or a non-ambiguous alias appears as a whole phrase in the requirement's title, Requirement, Rationale, Preconditions or Acceptance evidence. Store the matched quote.
  2. LLM proposals: JSON schema `{requirement_id, object (from the vocabulary), quote}`. A proposal is valid only if the quote is verbatim in that requirement's text and the object is in the vocabulary. Ambiguous matches also go here.
  3. Write `processed/srs_object_link_proposals.csv` with `requirement_id, object, quote, matched_by (deterministic|llm|ambiguous), status (auto_accepted|needs_review), approved`. Insert only auto_accepted rows and rows I mark `approved=yes`.
  4. Do not create a BusinessObject with zero linked requirements.

### R7. Descriptions (deterministic templates, no LLM)

Omit any sentence whose data is missing. Cap each free-text field at 450 characters at a word boundary. Report any description over about 900 characters. Existing entity descriptions are never changed. All counts come from validated links.

```
Requirement (FR):  Requirement FR-CRM-001 is a functional requirement for the CRM module, titled {title}.
                   {Requirement sentence}. Rationale: {rationale}. Acceptance evidence: {acceptance_evidence}.
Requirement (NFR): Requirement NFR-007 is a non-functional requirement ({quality attribute}): {text}.
Requirement (BR):  Requirement BR-017 is a business rule ({rule name}): {mandatory behavior}.
BusinessProcess:   BusinessProcess {name} is an end-to-end business process in the SRS. {section 3 text}.
                   It is supported by {n} requirements and involves modules {module list}.
BusinessObject:    BusinessObject {name} is a business record type listed in SRS chapters {chapters}.
                   {glossary definition if the glossary has one}. It appears in {n} requirements,
                   for example {up to 3 requirement IDs}.
```

Relationship descriptions and keywords:

```
BELONGS_TO:      "Requirement FR-CRM-001 belongs to the CRM module according to the SRS chapter that defines it."
                 keywords "BELONGS_TO, requirement, module"
SUPPORTS:        "Requirement FR-CRM-001 supports the Lead-to-cash business process; SRS table 30.1 assigns the CRM
                 requirement family to it."   keywords "SUPPORTS, business process, traceability"
PARTICIPATES_IN: "Module CRM participates in Lead-to-cash because SRS table 30.1 assigns the CRM requirement
                 family to it."   keywords "PARTICIPATES_IN, module, business process"
INVOLVES:        "Requirement FR-SAL-001 involves the Quotation business object; the requirement states: {quote}."
                 keywords "INVOLVES, business object, requirement"
```

### R8. Chunks

Check every chunk with the BGE-M3 tokenizer against `EMBEDDING_MAX_SEQ_LEN`. Never truncate silently. `source_id` uses `SRS_DATA_VERSION`, for example `srs_v1:FR-CRM-001`.

- One chunk per FR, NFR and BR: header (ID, kind, title, module), then its unique fields (title, Requirement, Rationale, Preconditions, Acceptance evidence for FR).
- The two boilerplate flow texts (Main flow, Exception handling) are stored once each as shared chunks, not repeated per requirement.
- One chunk per chapter (Purpose and scope plus Principal business records), per AC item, per Appendix A scenario, per section 3 process, for table 30.1, for section 2.3 and for glossary groups. Split any text that is too long by heading.
- Each Requirement entity's `source_id` points to its own chunk. BusinessProcess and BusinessObject entities point to their section 3 and chapter chunks. Verify the `source_id` to chunk mapping with the mechanism proven in the earlier probe. Every `source_id` must resolve to an existing chunk.

### R9. LLM usage

- Ollama on Kaggle via a Cloudflare tunnel (`kaggle_ollama_endpoint.ipynb`). `OLLAMA_HOST` changes every session and comes from `.env`, with `OLLAMA_MODEL`.
- LLM output is a proposal or an audit result, never inserted directly. Accept an output only if its quote appears verbatim in the source block and every name belongs to an allowed list. Everything else goes to a review file.
- Deterministic parsing and the YAML files are authoritative. The LLM audit proposes a module for each requirement; disagreements go to `processed/srs_llm_review.csv`.

### R10. Workspaces, idempotency, no redo

- Trial workspace `SRS_TRIAL_WORKSPACE=prism_qa_srs_trial` receives the SRS data plus the existing Module entities taken unchanged from `processed/entities.jsonl` (descriptions byte-identical), so the trial faithfully rehearses the promotion.
- `processed/srs_ingestion_manifest.json` records the dataset fingerprint (PDF SHA-256, YAML SHA-256s), configuration fingerprint (embedding model, dimension, max length, chunk format version, `SRS_DATA_VERSION`) and per-batch status. A batch is complete only after insertion and flush succeed and counts are verified. Reruns print a plan and skip completed batches. Probe results so far: re-sending an entity merges its `source_id` and re-embeds it, and re-sent chunks are re-embedded. Never re-send what is already up to date.
- `scripts/snapshot_state.py` and `processed/baseline_snapshot.json` already exist from the OCR work. Reuse them for the regression proof.

---

## Stage 0 — Preparation check

Goal: confirm the project can start Phase 3. Change nothing except `.env` additions.

1. Append to `.env` without overwriting or printing secrets: `SRS_PATH`, `SRS_DATA_VERSION=v1`, `SRS_TRIAL_WORKSPACE=prism_qa_srs_trial`, `OLLAMA_HOST=` (empty), `OLLAMA_MODEL=qwen2.5:7b-instruct`, `OLLAMA_NUM_CTX=32768`. Confirm `SRS_PATH` points to an existing file and report its SHA-256 and page count.
2. Read-only on `testcases.csv`: print the number of distinct `requirement_id` values and the format patterns (digits replaced by `#`) with counts, plus 10 sample values. Report whether any value equals an SRS ID pattern (`FR-`, `NFR-`, `BR-`).
3. Report which PDF text-extraction libraries are installed. Do not install anything yet.
4. Check that `config/benchmark_questions.txt` exists and count its questions. Report free disk space.

Stop and report.

## Stage 1 — LLM endpoint

Goal: all LLM generation in the codebase goes through one module that reaches the Kaggle endpoint.

1. `src/llm/endpoint.py`, the only place that talks to Ollama (no other file may call `ollama` or hardcode a host):
   - Settings from `.env` (host, model, `OLLAMA_NUM_CTX` default 32768, timeout, retries).
   - Async chat with optional JSON-schema structured output (`format=schema`), temperature 0 and a fixed seed by default. Stream internally so long generations are not cut by the tunnel's idle limit of about 100 seconds.
   - Retries with backoff for connection errors and HTTP 502, 503 and 524. A clear message when the host is empty or unreachable ("start the Kaggle notebook and update OLLAMA_HOST").
   - On-disk cache under `processed/llm_cache/` keyed by a hash of (model, prompt version, messages, schema), so reruns never repeat a call.
   - A factory returning LightRAG's `llm_model_func` and `llm_model_kwargs` (host, `options.num_ctx`). Use LightRAG's native Ollama function if it supports this, otherwise a thin wrapper. Verify against the installed version.
2. `scripts/check_llm_endpoint.py`: list models, confirm `OLLAMA_MODEL` exists, make one structured-output call, report latency, and run a long-context test (about 8,000 tokens with a fact near the start) to prove `num_ctx` is not silently truncating.
3. If `indexer.py` builds a placeholder LLM function, switch it to the factory only if existing behavior and output stay identical. Otherwise report and leave it.

Stop after each file. Final report: real output of the check script.

## Stage 2 — Parse the SRS

Goal: a deterministic parser whose counts match the SRS's own coverage index.

1. Write `config/srs_module_map.yaml` from R4. Resolve module names against `processed/entities.jsonl`. Show it and wait for my confirmation before continuing.
2. `src/ingestion/srs_parser.py` (no LLM): extract text, strip headers and footers, skip pages 3 to 8, and parse FR blocks, the NFR, BR and AC tables, Appendix A, Appendix B, section 3, section 30.1, each chapter's Purpose and scope and Principal business records, and the glossary. Write `processed/srs_blocks.jsonl`.
3. Validate: counts equal 115, 20, 20, 18 and 15; IDs unique; every FR has all six fields (list exceptions); the parsed ranges equal Appendix B.
4. Print 5 random parsed requirements next to the raw page text so I can compare them, and the parsed section 30.1 table.

Stop and report.

## Stage 3 — Process map and object vocabulary

Goal: the two files that decide what the graph says. Nothing is built.

1. Append the amendments section (R2) to `PRISM_SPEC.md`.
2. Write `config/srs_process_map.yaml` following R5, parsing section 3 and table 30.1 from `srs_blocks.jsonl`. Mark every entry `stated` or `interpreted` and list the NOT STATED families.
3. Write `config/srs_business_objects.yaml` following R6, plus the list of excluded items with reasons and the ambiguous aliases.
4. Print summary statistics: number of processes, objects, interpreted links, excluded items.

Stop. I will edit both files. Do not continue until I confirm.

## Stage 4 — Build the SRS data offline

Goal: all entities, relationships and chunks as files. No insertion, no LLM writes.

Extend, do not duplicate: `ontology.py`, `entity_registry.py`, `structured_extractor.py`, `validator.py`, `kg_builder.py`. New file: `src/knowledge_graph/srs_llm_audit.py` (calls only through `src/llm/endpoint.py`). One file at a time.

1. Entities, relationships and chunks following R7 and R8, using the confirmed YAML files. Write `processed/srs_entities.jsonl`, `srs_relationships.jsonl`, `srs_chunks.jsonl`.
2. Deterministic object links (R6 step 1) and `processed/srs_object_link_proposals.csv`.
3. LLM audit (R6 step 2 and R9): module audit and object proposals. Write `processed/srs_llm_review.csv`. Nothing from the LLM is inserted.
4. CSV alignment check (read-only): compare SRS requirement names to existing Requirement entities. If any names collide, stop and report.
5. Validator additions: every edge has evidence; every endpoint exists; only allowed types; every `source_id` resolves to a chunk; every chunk is within the token limit; no BusinessObject with zero requirements; objects linked to more than 25% of FR requirements (supernode check); percent of FR with at least one object link; the unlinked-by-design list.

Report counts per type and relationship, three example descriptions per entity type, chunk token statistics, and the validator results. Stop.

## Stage 5 — Apply my review decisions

Goal: freeze the reviewed inputs.

I will have filled `approved` in `processed/srs_object_link_proposals.csv` and edited the YAML files and `srs_llm_review.csv` decisions. Then:

1. Rebuild `processed/srs_*.jsonl` so that only auto_accepted and `approved=yes` object links are included. Reject rows with an empty `approved` that are `needs_review`.
2. Re-run the validator and print the final counts and the supernode check.
3. Record the YAML SHA-256s in `srs_ingestion_manifest.json` (status: not inserted).

Stop and report.

## Stage 6 — Probe how LightRAG handles the SRS relationships

Goal: learn the safe insertion method before touching any real workspace.

Use a throwaway workspace and delete it afterwards (files and its Neo4j data, only that workspace). Seed it with two existing Module entities from `processed/entities.jsonl` and report with real output:

1. A relationship that references an existing Module in `src_id`/`tgt_id` but is sent without that Module entity: does LightRAG create a stub or placeholder? Does it overwrite the existing description? Does it fail?
2. The same relationship with the Module entity included unchanged: what is re-embedded?
3. A relationship whose endpoint exists in neither the payload nor the workspace.
4. Whether `Requirement`, `BusinessProcess` and `BusinessObject` entities with the new relationship keywords are stored and retrievable normally.

Stop and report which method the promotion should use.

## Stage 7 — Trial build

Goal: the SRS graph in `SRS_TRIAL_WORKSPACE`, reviewed by me. `prism_qa` stays untouched.

1. Insert in batches with `ainsert_custom_kg`: SRS chunks, SRS entities, relationships, and the existing Module entities unchanged (R10). Use the manifest, skip completed batches, flush after each batch.
2. Report counts per type and relationship in Neo4j and in the vector files, and that vector counts equal the inserted counts.
3. Print 30 random auto-accepted INVOLVES edges with their quotes, every SUPPORTS and PARTICIPATES_IN edge family, and the unlinked-by-design list.
4. Run these with the native context-only method used for `baseline_contexts.json` (the LLM endpoint must be reachable if keyword extraction needs it) and show the retrieved context:
   (1) Which requirements support the procure-to-pay process?
   (2) Which requirements involve invoices, and in which modules?
   (3) Which modules take part in the lead-to-cash process?
   (4) What business objects does the Rental module work with?
   Then run every question in `config/benchmark_questions.txt` and show whether the expected answer is in the context.

Stop and wait for my review.

## Stage 8 — Promote to the main workspace

Goal: add the SRS to `prism_qa` without changing anything that exists.

1. Ask me to type "dump confirmed" after I have stopped the DBMS in Neo4j Desktop and created a Neo4j dump. Do not continue without it.
2. Re-run `scripts/snapshot_state.py` into a new snapshot and make a timestamped file backup of the main workspace storage.
3. Insert the exact same prepared data into `prism_qa` using the method found in Stage 6, with the manifest and batch skipping. Only the Module entities that must be re-sent may be re-sent, with byte-identical descriptions.
4. Regression proof: every existing entity description is byte-identical (compare the `descriptions_sha256` approach from the baseline for all pre-existing entities); Neo4j counts increased only by the SRS additions; CSV and log chunks are unchanged; every existing file in `processed/` has an identical SHA-256.
5. Re-run the baseline contexts and my benchmark questions on `prism_qa`. Report every difference and why.

Stop. Do not delete the trial workspace until I say so. When I do, provide a dry-run-first script hard-coded to refuse any workspace other than `SRS_TRIAL_WORKSPACE`.
