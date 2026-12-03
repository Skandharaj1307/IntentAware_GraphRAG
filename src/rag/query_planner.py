"""Map user intent to a validated retrieval plan over the PRISM ontology."""

import json
import re
from dataclasses import dataclass

from src.knowledge_graph.ontology import ALLOWED_RELATIONSHIPS, EntityType
from src.rag.identifier_extractor import extract_entity_names


MAX_DEPTH = 4
RELATIONS = tuple(sorted({relation.value for _, relation, _ in ALLOWED_RELATIONSHIPS}))
PROPERTIES = {
    "Defect": {"severity", "priority", "status", "title", "assigned_to", "reported_by", "fix_version",
               "bug_type", "reproducibility", "created_date", "resolved_date", "root_cause"},
    "TestCase": {"severity", "priority", "status", "risk", "automation_status", "acceptance_criteria"},
    "TestExecution": {"status", "browser", "os", "duration_seconds", "execution_date", "tester"},
}
_TARGETS = {
    "Defect": r"defects?|bugs?", "TestCase": r"test\s*cases?|tests?", "TestExecution": r"executions?|test runs?",
    "Requirement": r"requirements?|specifications?", "Build": r"builds?", "Environment": r"environments?",
    "Module": r"modules?", "Feature": r"features?", "ErrorSignature": r"error signatures?",
    "BusinessProcess": r"business processes?", "BusinessObject": r"business objects?",
}
_ANALYSIS = re.compile(r"\b(why|analy[sz]\w*|explain|similar|recommend\w*|suggest\w*|regression tests?|"
                       r"root cause|compare|summari[sz]\w*|investigat\w*)\b", re.I)
_SIMILARITY = re.compile(r"\b(?:similar(?:ity|ities)?|resembl\w*|look[ -]alikes?|(?:defects?|bugs?|ones) like|"
                         r"analogous|related defects|same (?:reported )?(?:root cause|symptoms?|error signature) as)\b")
_COMPARISON = re.compile(r"\b(?:compar\w*|versus|vs\.?|differ\w*|in common|same as)\b")


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    seeds: tuple[str, ...] = ()
    intent: str = "semantic lookup"
    strategy: str = "native"
    targets: tuple[str, ...] = ()
    properties: tuple[str, ...] = ()
    relations: tuple[str, ...] = ()
    max_depth: int = 0
    aggregation: str | None = None
    semantic_required: bool = True
    method: str = "rule-based"
    planning_fallback: str | None = None
    semantic_targets: tuple[str, ...] = ()
    planning_failure_detail: str | None = None


def ontology_paths(source: str, target: str, relations, depth: int) -> list[tuple]:
    """Return shortest simple type paths with the logical traversal direction."""
    frontier = [(source, (), {source})]
    for _ in range(depth):
        next_frontier, found = [], []
        for current, path, visited in frontier:
            for left, predicate, right in sorted(ALLOWED_RELATIONSHIPS):
                if predicate not in relations or current not in (left, right):
                    continue
                outgoing = current == left
                neighbor = right if outgoing else left
                if neighbor in visited:
                    continue
                step = (*path, (neighbor.value, predicate.value, outgoing))
                if neighbor == target:
                    found.append(step)
                else:
                    next_frontier.append((neighbor, step, visited | {neighbor}))
        if found:
            return found
        frontier = next_frontier
    return []


def _paths(seeds, targets, relations, depth):
    return [path for seed in seeds for target in targets
            for path in ontology_paths(seed.split()[0], target, relations, depth)]


class QueryPlanner:
    def __init__(self, ceiling: int, llm=None):
        self.ceiling = ceiling
        self.llm = llm

    async def plan(self, question: str) -> RetrievalPlan:
        seeds = tuple(extract_entity_names(question))
        text = question.casefold().strip().rstrip("?.!")
        kinds = {seed.split()[0] for seed in seeds}
        targets = tuple(kind for kind, pattern in _TARGETS.items() if re.search(rf"\b(?:{pattern})\b", text)
                        and kind not in kinds)
        # Only count scopes with no unparsed filter. The LLM cannot authorize an exact count.
        for kind, nouns in _TARGETS.items():
            aggregate = re.fullmatch(
                rf"(how many|count|(?:list|show|give me) (?:all|every))\s+(?:the\s+)?(?:{nouns})"
                r"(?:\s+(?:are\s+)?(?:associated with|linked to|related to|for|covering|covered by|in)\s+(.+?))?"
                r"(?:\s+(?:are there|in total))?", text,
            )
            if aggregate:
                scope = aggregate[2] or ""
                mentions = re.findall(r"(?:bug|tc|exec|req|b|nfr|br|fr)[- _‐‑–—]+(?:[a-z]+[- _‐‑–—]+)?[0-9]+", scope)
                remainder = scope
                for mention in mentions:
                    remainder = remainder.replace(mention, "", 1)
                if (not scope and not seeds) or (seeds and scope and re.fullmatch(
                        r"[\s,]*(?:(?:and|or|the|test case|execution|requirement|defect|bug|build)[\s,]*)*", remainder)):
                    plan = self._targeted(seeds, (kind,), RELATIONS)
                    if plan or not seeds:
                        return RetrievalPlan(seeds, "aggregation", "deterministic", (kind,), (),
                                             plan.relations if plan else (), plan.max_depth if plan else 0,
                                             "count" if aggregate[1] in {"how many", "count"} else "list", False)
        if not seeds:
            return RetrievalPlan()

        if kinds == {"Defect"} and not re.search(r"\b(?:how many|count)\b", text):
            if _COMPARISON.search(text) and len(seeds) >= 2:
                return RetrievalPlan(seeds, "comparison", "combined", semantic_targets=("Defect",))
            if _SIMILARITY.search(text):
                return RetrievalPlan(seeds, "similarity", "combined", semantic_targets=("Defect",))

        if re.search(r"\b(?:how many|count|all|every)\b", text):
            return self._hybrid(seeds, intent="unresolved aggregation scope")

        if _ANALYSIS.search(text) or _COMPARISON.search(text):
            intent = ("comparison" if _COMPARISON.search(text) else "similarity" if _SIMILARITY.search(text) else "recommendation"
                      if re.search(r"\b(?:suggest|recommend|regression tests?)\b", text) else "analysis")
            return (self._hybrid(seeds, intent=intent) if self.llm is None
                    else await self._llm_plan(question, seeds, intent))

        labels = {"severity": r"severity|severe", "assigned_to": r"assigned to|assignee",
                  "resolved_date": r"resolved date|when\b.*\bresolved", "duration_seconds": r"duration|how long"}
        properties = tuple(sorted(key for key in set.intersection(*(PROPERTIES.get(k, set()) for k in kinds))
                                  if re.search(rf"\b(?:{labels.get(key, key.replace('_', ' '))})\b", text)))
        factual = re.search(r"^(?:what|which|who|when|give|tell|show|find|list|how severe|how long)\b", text)
        qualified = re.search(r"\b(?:if|where|except|excluding|only|versus|between|before|after|during|highest|lowest)\b", text)
        if factual and not qualified and not re.search(r"\b(?:how many|count|all)\b", text):
            if properties and not targets:
                return RetrievalPlan(seeds, "property lookup", "deterministic", properties=properties,
                                     semantic_required=False)
            if targets and not properties:
                relations = RELATIONS
                if ((targets == ("Build",) and kinds == {"Defect"})
                        or (targets == ("Defect",) and kinds == {"Build"})):
                    if re.search(r"\b(?:fix\w*|resolv\w*|patch\w*)\b", text):
                        relations = ("FIXED_IN_BUILD",)
                    elif re.search(r"\b(?:found|detect\w*|discover\w*|report\w*)\b", text):
                        relations = ("FOUND_IN_BUILD",)
                plan = self._targeted(seeds, targets, relations)
                if plan:
                    return plan
        if self.llm is not None:
            return await self._llm_plan(question, seeds)
        return self._hybrid(seeds)

    def _targeted(self, seeds, targets, relations):
        paths = _paths(seeds, targets, relations, self.ceiling)
        if paths:
            return RetrievalPlan(seeds, "relationship lookup", "deterministic", targets, (),
                                 tuple(sorted({step[1] for path in paths for step in path})),
                                 max(map(len, paths)), semantic_required=False)
        return None

    def _hybrid(self, seeds, *, intent="open-ended lookup", failure=None, detail=None):
        return RetrievalPlan(seeds, intent, "combined", relations=RELATIONS, max_depth=self.ceiling,
                             planning_fallback=failure, planning_failure_detail=detail,
                             semantic_targets=("Defect",) if intent in {"similarity", "comparison"} else ())

    async def _llm_plan(self, question, seeds, fallback_intent="open-ended lookup"):
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "intent": {"enum": ["analysis", "similarity", "comparison", "recommendation", "relationship lookup", "property lookup"]},
                "strategy": {"enum": ["native", "deterministic", "combined"]},
                "targets": {"type": "array", "uniqueItems": True, "items": {"enum": sorted(e.value for e in EntityType)}},
                "properties": {"type": "array", "uniqueItems": True,
                               "items": {"enum": sorted(set().union(*PROPERTIES.values()))}},
                "relations": {"type": "array", "uniqueItems": True, "items": {"enum": list(RELATIONS)}},
                "max_depth": {"type": "integer", "minimum": 0, "maximum": self.ceiling},
            },
        }
        schema["required"] = list(schema["properties"])
        validating = False
        try:
            raw = await self.llm(question, system_prompt=(
                "Plan retrieval for the question only. Prefer combined for causal, similarity, comparison or recommendation queries. "
                "For similarity and comparison, targets are semantic candidate types, even if they match a seed type. "
                "Use deterministic only for explicit factual lookups with no unsupported filters. "
                "Return only JSON conforming to the supplied schema. Never generate Cypher. "
                f"Canonical seed entities: {seeds}. Ontology (source, predicate, target): {sorted(ALLOWED_RELATIONSHIPS)}."
            ), format=schema, max_tokens=400)
            parsed = json.loads(raw)
            validating = True
            if not isinstance(parsed, dict) or parsed.keys() != schema["properties"].keys():
                raise ValueError("invalid plan shape")
            for key, spec in schema["properties"].items():
                value = parsed[key]
                if "enum" in spec and value not in spec["enum"]:
                    raise ValueError(f"invalid {key}")
                if spec.get("type") == "array" and (not isinstance(value, list) or
                        any(not isinstance(item, str) or item not in spec["items"]["enum"] for item in value) or
                        len(value) != len(set(value))):
                    raise ValueError(f"invalid {key}")
            depth = parsed["max_depth"]
            if type(depth) is not int or not 0 <= depth <= self.ceiling:
                raise ValueError("Invalid depth")
            strategy, intent = parsed["strategy"], parsed["intent"]
            targets, properties, relations = (tuple(parsed[key]) for key in ("targets", "properties", "relations"))
            if fallback_intent in {"similarity", "comparison"}:
                intent = fallback_intent
            if intent in {"similarity", "comparison"}:
                return RetrievalPlan(seeds, intent, "combined", method="LLM",
                                     semantic_targets=targets or ("Defect",))
            if intent in {"analysis", "recommendation"} or _ANALYSIS.search(question):
                strategy = "combined"
            elif strategy == "deterministic" and not (targets or properties):
                raise ValueError("Deterministic plan requires a target or a property")
            if any(prop not in PROPERTIES.get(seed.split()[0], ()) for prop in properties for seed in seeds):
                raise ValueError("Property is outside the seed ontology")
            paths = _paths(seeds, targets, relations, depth)
            if targets and strategy != "native" and not all(any(ontology_paths(seed.split()[0], target, relations, depth)
                    for seed in seeds) for target in targets):
                raise ValueError("graph target unreachable within the allowed relationships and depth")
            if paths:
                depth = max(map(len, paths))
            elif strategy == "native" or (properties and not targets and strategy == "deterministic"):
                depth = 0
            return RetrievalPlan(seeds, intent, strategy, targets, properties, relations, depth,
                                 semantic_required=strategy != "deterministic", method="LLM")
        except (json.JSONDecodeError, TypeError):
            return self._hybrid(seeds, intent=fallback_intent, failure="ValueError", detail="invalid plan JSON")
        except ValueError as exc:
            # Only our validation messages are safe to expose. Provider errors can contain request data.
            return self._hybrid(seeds, intent=fallback_intent, failure="ValueError",
                                detail=str(exc) if validating else "provider rejected the structured plan")
        except Exception as exc:
            return self._hybrid(seeds, intent=fallback_intent, failure=type(exc).__name__)
