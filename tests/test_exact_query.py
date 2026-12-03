import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.llm.endpoint import OllamaUnavailableError
from src.rag.identifier_extractor import extract_entity_names
from src.rag.query import QueryApplication, QuerySettings
from src.rag.query_planner import QueryPlanner


def test_identifier_normalization():
    assert extract_entity_names("(bug–1), BUG-000001, tc_7, exec-9, REQ-15, b-22, fr-acc-1, nfr-2, br-3") == [
        "Defect BUG-000001", "TestCase TC-000007", "TestExecution EXEC-000009",
        "Requirement REQ-0015", "Build B-0022", "Requirement FR-ACC-001",
        "Requirement NFR-002", "Requirement BR-003",
    ]
    assert not extract_entity_names("DEBUG-123 FR-012 NFR-AB-123 X-B-123 TC-123XX")


def test_exact_route_uses_native_retrieval_once_and_filters_structured_noise():
    exact = {
        "anchors": ["Defect BUG-000001"],
        "entities": [{"entity_name": "Defect BUG-000001", "description": "Exact record"}],
        "relationships": [],
        "chunks": [{"chunk_id": "exact", "content": "Defect evidence", "file_path": "defects.csv"}],
    }
    native = {"status": "success", "data": {
        "entities": [{"entity_name": "Defect BUG-000002"}],
        "relationships": [{"src_id": "Defect BUG-000001", "tgt_id": "Defect BUG-000002"}],
        "chunks": [{"chunk_id": "duplicate", "content": "Defect evidence"},
                   {"chunk_id": "noise", "content": "Unrelated BUG-000002"},
                   {"chunk_id": "support", "content": "BUG-000001 execution evidence"}],
    }}
    primary = SimpleNamespace(
        workspace="prism_qa", user_prompt_prefix="", tokenizer=SimpleNamespace(encode=str.split),
        aquery_data=AsyncMock(return_value=native),
        aquery_llm=AsyncMock(return_value={"llm_response": {"content": "Grounded answer"}}),
    )
    screenshots = SimpleNamespace(workspace="prism_qa_ocr", aquery_llm=AsyncMock())
    graph = SimpleNamespace(execute=AsyncMock(return_value=exact))
    app = QueryApplication(primary, screenshots, QuerySettings(), graph)

    async def check():
        result = await app.ask("What happened to BUG-1?", mode="local")
        assert result.text == "Grounded answer"
        assert result.mode == "local" and result.route == "combined"
        assert result.counts == {"entities": 1, "relationships": 0, "chunks": 2}
        assert primary.aquery_data.call_args.kwargs["param"].mode == "local"
        primary.aquery_data.assert_awaited_once()
        primary.aquery_llm.assert_awaited_once()
        generation = primary.aquery_llm.call_args.kwargs
        assert generation["param"].mode == "bypass"
        assert "BUG-000002" not in generation["system_prompt"]
        screenshots.aquery_llm.assert_not_called()

        primary.aquery_data.side_effect = OllamaUnavailableError()
        result = await app.ask("What happened to BUG-1?", view="data")
        assert not json.loads(result.text)["metadata"]["semantic_available"]
        result = await app.ask("What happened to BUG-1?")
        assert result.error == "OllamaUnavailableError"
        primary.aquery_llm.assert_awaited_once()
        screenshots.aquery_llm.assert_not_called()

    asyncio.run(check())


def test_adaptive_planning_and_validation():
    llm = AsyncMock(return_value='{"cypher":"RETURN 1"}')
    planner = QueryPlanner(4, llm)

    async def check():
        examples = (
            ("How severe is BUG-1?", "deterministic", 0, ()),
            ("Which build fixed bug-1?", "deterministic", 1, ("FIXED_IN_BUILD",)),
            ("Which test case is linked to BUG-1?", "deterministic", 2, ("EXECUTES", "FOUND_IN_EXECUTION")),
            ("Which requirement does BUG-1 affect?", "deterministic", 3,
             ("COVERED_BY", "EXECUTES", "FOUND_IN_EXECUTION")),
            ("Explain the manufacturing workflow", "native", 0, ()),
        )
        for question, strategy, depth, relations in examples:
            plan = await planner.plan(question)
            assert (plan.strategy, plan.max_depth, plan.relations) == (strategy, depth, relations)
        plan = await planner.plan("How many defects are associated with TC-003557?")
        assert (plan.strategy, plan.aggregation, plan.max_depth) == ("deterministic", "count", 2)
        llm.assert_not_awaited()
        plan = await planner.plan("Why did BUG-1 occur?")
        assert (plan.strategy, plan.max_depth, plan.planning_fallback) == ("combined", 4, "ValueError")
        llm.assert_awaited_once()

    asyncio.run(check())


def test_sufficient_property_skips_native_retrieval():
    exact = {"anchors": ["Defect BUG-000001"], "entities": [
        {"entity_name": "Defect BUG-000001", "properties": {"severity": [{"value": "Major"}]}}
    ], "relationships": [], "chunks": []}
    primary = SimpleNamespace(
        workspace="prism_qa", user_prompt_prefix="", tokenizer=SimpleNamespace(encode=str.split),
        aquery_data=AsyncMock(), aquery_llm=AsyncMock(return_value={"llm_response": {"content": "Major"}}),
    )
    graph = SimpleNamespace(execute=AsyncMock(return_value=exact))
    app = QueryApplication(primary, SimpleNamespace(workspace="prism_qa_ocr"), QuerySettings(), graph)

    async def check():
        result = await app.ask("What is the severity of BUG-1?")
        assert result.text == "Major" and result.route == "deterministic"
        assert graph.execute.call_args.args[0].max_depth == 0
        primary.aquery_data.assert_not_awaited()
        assert primary.aquery_llm.call_args.kwargs["param"].mode == "bypass"
        primary.aquery_llm.assert_awaited_once()

    asyncio.run(check())


def test_similarity_validates_same_type_as_a_semantic_target_and_keeps_candidates():
    callback = AsyncMock(return_value=json.dumps({
        "intent": "similarity", "strategy": "combined", "targets": ["Defect"],
        "properties": [], "relations": [], "max_depth": 0,
    }))
    planner = QueryPlanner(3, callback)
    exact = {"anchors": ["Defect BUG-000001"], "entities": [{"entity_name": "Defect BUG-000001"}],
             "relationships": [], "chunks": [{"chunk_id": "seed", "file_path": "defects.csv", "content":
                 "Defect BUG-000001\ndescription: Transfer validation failed\nroot_cause: Source report\nmodule: Purchase"}]}
    native = {"status": "success", "data": {
        "entities": [{"entity_name": "Defect BUG-000002", "entity_type": "Defect", "description": "Transfer rejected"},
                     {"entity_name": "Module Unrelated", "entity_type": "Module"}],
        "relationships": [],
        "chunks": [exact["chunks"][0], {"chunk_id": "candidate", "file_path": "defects.csv", "content":
                   "Defect BUG-000002\ndescription: Transfer validation rejected\nmodule: Inventory\nbug_type: Workflow"},
                   {"chunk_id": "noise", "content": "TestCase TC-444444 unrelated"}],
    }}
    primary = SimpleNamespace(workspace="prism_qa", user_prompt_prefix="",
                              tokenizer=SimpleNamespace(encode=str.split), aquery_data=AsyncMock(return_value=native))
    graph = SimpleNamespace(execute=AsyncMock(return_value=exact))
    app = QueryApplication(primary, SimpleNamespace(workspace="prism_qa_ocr"), QuerySettings(), graph, planner)

    async def check():
        question = "Find defects similar to BUG-000001"
        result = await app.ask(question, view="data")
        data = json.loads(result.text)
        metadata = data["metadata"]
        assert metadata["plan"]["method"] == "rule-based" and metadata["plan"]["max_depth"] == 0
        callback.assert_not_awaited()
        enriched = primary.aquery_data.call_args.args[0]
        assert question in enriched and "Transfer validation failed" in enriched and "Source report" in enriched
        assert [row["chunk_id"] for row in data["data"]["chunks"]] == ["seed", "candidate"]
        assert [row["entity_name"] for row in data["data"]["entities"]] == ["Defect BUG-000001", "Defect BUG-000002"]
        assert [metadata[key]["chunks"] for key in ("semantic_counts", "semantic_relevant_counts",
                                                    "semantic_fused_counts")] == [3, 2, 1]
        assert metadata["semantic_discarded"] == {"entity_outside_candidate_scope": 1,
                                                  "chunk_outside_candidate_scope": 1, "chunk_duplicate": 1}
        prompt = await app.ask(question, view="prompt")
        assert "unverified hypothesis" in prompt.text and "source-reported causes" in prompt.text

        comparison = await planner.plan("Compare BUG-000001 and BUG-000002")
        assert comparison.intent == "comparison"
        callback.assert_not_awaited()
        validated = await planner._llm_plan(question, ("Defect BUG-000001",))
        assert validated.method == "LLM" and validated.semantic_targets == ("Defect",) and not validated.targets

    asyncio.run(check())
