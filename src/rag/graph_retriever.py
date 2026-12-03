"""Bounded, read-only traversal of the ingested PRISM QA graph."""

from collections import defaultdict
import re

from lightrag.constants import GRAPH_FIELD_SEP
from neo4j import READ_ACCESS

from src.knowledge_graph.ontology import ALLOWED_RELATIONSHIPS, ROW_ENTITY_TYPES
from src.rag.query_planner import MAX_DEPTH, RetrievalPlan, ontology_paths


_MAX_ENTITIES = 48
_MAX_EDGES = 64
_PER_NEIGHBOR_TYPE = 4
_MAX_SOURCE_CHUNKS = 24

_RULES = defaultdict(list)
for source, relation, target in sorted(ALLOWED_RELATIONSHIPS):
    _RULES[source].append({"kind": target, "keyword": relation, "outgoing": True})
    _RULES[target].append({"kind": source, "keyword": relation, "outgoing": False})

# The ingestion adapter stores logical predicates in keywords and uses a single
# physical edge type. Physical edge direction does not encode logical direction.
_NEIGHBORS = """
UNWIND $frontier AS source
MATCH (a:prism_qa {entity_id: source.name})
UNWIND source.rules AS rule
CALL (a, rule) {
    MATCH (a)-[r:DIRECTED]-(b:prism_qa {entity_type: rule.kind})
    WHERE rule.keyword IN [keyword IN split(r.keywords, ',') | trim(keyword)]
    RETURN b, r ORDER BY (b.entity_id IN $anchors) DESC,
        (b.entity_id IN $seen) ASC, b.entity_id
    LIMIT $per_kind
}
RETURN a.entity_id AS origin, properties(b) AS neighbor,
       properties(r) AS relationship, rule.keyword AS predicate, rule.outgoing AS outgoing
ORDER BY (neighbor.entity_id IN $anchors) DESC,
         (neighbor.entity_type IN $row_types OR neighbor.entity_type = 'Requirement') DESC,
         origin, neighbor.entity_id, predicate
LIMIT $edge_limit
"""


def _trace_query(depth: int, aggregation: bool) -> str:
    # Only fixed clause templates and local integer variable names form the query.
    query = ["UNWIND $names AS name MATCH (n0:prism_qa {entity_id: name})"]
    for i in range(1, depth + 1):
        prior = ", ".join(f"n{j}" for j in range(i))
        query.append(f"MATCH (n{i-1})-[r{i}:DIRECTED]-(n{i}:prism_qa) "
                     f"WHERE n{i}.entity_type = $steps[{i-1}].kind AND NOT n{i} IN [{prior}] "
                     f"AND $steps[{i-1}].predicate IN [k IN split(r{i}.keywords, ',') | trim(k)]")
    if aggregation:
        query.append(f"RETURN DISTINCT n{depth}.entity_id AS entity_id")
    else:
        nodes = ", ".join(f"properties(n{i})" for i in range(depth + 1))
        edges = ", ".join(f"properties(r{i})" for i in range(1, depth + 1))
        order = ", ".join(f"n{i}.entity_id" for i in range(depth + 1))
        query.append(f"RETURN [{nodes}] AS nodes, [{edges}] AS edges ORDER BY {order} LIMIT $limit")
    return "\n".join(query)


class GraphRetriever:
    def __init__(self, driver, database: str, chunks, *, depth: int = 3):
        if not 1 <= depth <= MAX_DEPTH:
            raise ValueError(f"GRAPH_MAX_DEPTH must be between 1 and {MAX_DEPTH}.")
        self.driver = driver
        self.database = database
        self.chunks = chunks
        self.depth = depth

    async def retrieve(self, names: list[str]) -> dict:
        async with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as session:
            return await session.execute_read(self._retrieve, names[:_MAX_ENTITIES])

    async def execute(self, plan: RetrievalPlan) -> dict:
        async with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as session:
            return await session.execute_read(self._planned, plan)

    async def _planned(self, tx, plan):
        if not (plan.properties or plan.targets or plan.aggregation):
            return await self._retrieve(tx, list(plan.seeds)[:_MAX_ENTITIES],
                                        depth=min(plan.max_depth, self.depth), relations=plan.relations)
        names = list(plan.seeds if plan.aggregation else plan.seeds[:_MAX_ENTITIES])
        rows = await tx.run(
            "UNWIND $names AS name MATCH (n:prism_qa {entity_id: name}) RETURN properties(n) AS node", names=names,
        )
        roots = {row["node"]["entity_id"]: row["node"] for row in await rows.data()}
        anchors = [name for name in names if name in roots]
        nodes = {name: roots[name] for name in anchors}
        edges, paths, hits = {}, [], set()
        reached_depth = 0
        if plan.aggregation and not names:
            projection = "count(DISTINCT n.entity_id)" if plan.aggregation == "count" else "collect(DISTINCT n.entity_id)"
            result = await tx.run(f"MATCH (n:prism_qa) WHERE n.entity_type = $target RETURN {projection} AS value",
                                  target=plan.targets[0])
            value = (await result.single())["value"]
            aggregation = {"kind": plan.aggregation, "count": value if isinstance(value, int) else len(value)}
            if plan.aggregation == "list":
                aggregation["matches"] = sorted(value)
            return dict(await self._evidence(anchors, nodes, edges), aggregation=aggregation)

        for seed in anchors:
            for target in plan.targets:
                found = False
                for path in ontology_paths(roots[seed]["entity_type"], target, plan.relations,
                                           min(plan.max_depth, self.depth)):
                    steps = [{"kind": kind, "predicate": predicate} for kind, predicate, _ in path]
                    result = await tx.run(_trace_query(len(path), bool(plan.aggregation)), names=[seed], steps=steps,
                                          limit=_PER_NEIGHBOR_TYPE)
                    records = await result.data()
                    if records or plan.aggregation:
                        reached_depth = max(reached_depth, len(path))
                    if plan.aggregation:
                        hits.update(record["entity_id"] for record in records)
                        continue
                    for record in records:
                        path_nodes = record["nodes"]
                        ids = [node["entity_id"] for node in path_nodes]
                        if len(set(ids) | nodes.keys()) > _MAX_ENTITIES or len(edges) + len(path) > _MAX_EDGES:
                            break
                        nodes.update(zip(ids, path_nodes))
                        for index, (_, predicate, outgoing) in enumerate(path):
                            left, right = ids[index:index + 2]
                            if not outgoing:
                                left, right = right, left
                            edges.setdefault((left, predicate, right), dict(record["edges"][index],
                                             src_id=left, predicate=predicate, tgt_id=right))
                        paths.append({"entities": ids, "relationships": [step[1] for step in path],
                                      "reverse": [not step[2] for step in path]})
                        found = True
                    if found:
                        break

        evidence = await self._evidence(anchors, nodes, edges)
        evidence.update(paths=paths, actual_depth=reached_depth)
        if plan.aggregation and len(anchors) == len(names):
            evidence["aggregation"] = {"kind": plan.aggregation, "count": len(hits)}
            if plan.aggregation == "list":
                evidence["aggregation"]["matches"] = sorted(hits)
        if plan.properties:
            by_id = {chunk["chunk_id"]: chunk for chunk in evidence["chunks"]}
            for node in evidence["entities"]:
                if node["entity_name"] not in roots:
                    continue
                values = {}
                for key in plan.properties:
                    matches = []
                    if node.get(key) not in (None, ""):
                        matches.append({"value": node[key], "source": node.get("file_path")})
                    for chunk_id in node.get("source_id", "").split(GRAPH_FIELD_SEP):
                        chunk = by_id.get(chunk_id)
                        if chunk and chunk["content"].splitlines()[0].strip() == node["entity_name"]:
                            match = re.search(rf"^{re.escape(key)}:[ \t]*([^\r\n]+)", chunk["content"], re.M)
                            if match and match[1].strip():
                                matches.append({"value": match[1].strip(), "source": chunk.get("file_path"),
                                                "chunk_id": chunk_id})
                    if matches:
                        values[key] = matches
                node["properties"] = values
        return evidence

    async def _retrieve(self, tx, names: list[str], *, depth=None, relations=None) -> dict:
        result = await tx.run(
            "UNWIND $names AS name MATCH (n:prism_qa {entity_id: name}) RETURN properties(n) AS node",
            names=names,
        )
        roots = {row["node"]["entity_id"]: row["node"] for row in await result.data()}
        anchors = [name for name in names if name in roots]
        nodes = {name: roots[name] for name in anchors}
        edges = {}
        frontier = anchors
        reached_depth = 0
        paths = []
        prefixes = {name: {"entities": [name], "relationships": [], "reverse": []} for name in anchors}
        for hop in range(self.depth if depth is None else depth):
            if not frontier or len(edges) >= _MAX_EDGES:
                break
            result = await tx.run(
                _NEIGHBORS,
                frontier=[{"name": name, "rules": [
                    rule for rule in _RULES[nodes[name]["entity_type"]]
                    if (relations is None or rule["keyword"] in relations)
                    and (name in roots or nodes[name]["entity_type"] in ROW_ENTITY_TYPES
                         or (rule["outgoing"] and rule["kind"] not in ROW_ENTITY_TYPES))
                ]} for name in frontier],
                anchors=anchors, seen=list(nodes), per_kind=_PER_NEIGHBOR_TYPE,
                row_types=sorted(ROW_ENTITY_TYPES), edge_limit=_MAX_EDGES * 2,
            )
            frontier = []
            for row in await result.data():
                if len(edges) >= _MAX_EDGES:
                    break
                node = row["neighbor"]
                name = node["entity_id"]
                if name not in nodes:
                    if len(nodes) >= _MAX_ENTITIES:
                        continue
                    nodes[name] = node
                    frontier.append(name)
                    parent = prefixes[row["origin"]]
                    prefixes[name] = {"entities": [*parent["entities"], name],
                                      "relationships": [*parent["relationships"], row["predicate"]],
                                      "reverse": [*parent["reverse"], not row["outgoing"]]}
                    paths.append(prefixes[name])
                    reached_depth = hop + 1
                source, target = row["origin"], name
                if not row["outgoing"]:
                    source, target = target, source
                key = (source, row["predicate"], target)
                edges.setdefault(key, dict(row["relationship"], src_id=source, tgt_id=target,
                                           predicate=row["predicate"]))

        return dict(await self._evidence(anchors, nodes, edges), paths=paths, actual_depth=reached_depth)

    async def _evidence(self, anchors, nodes, edges):
        entities = [dict(node, entity_name=name) for name, node in nodes.items()]
        relationships = list(edges.values())
        # Give the anchor and each verified relationship a chance to contribute
        # evidence before taking additional sources from aggregate entities.
        sources = [row.get("source_id", "").split(GRAPH_FIELD_SEP)
                   for row in [*(nodes[name] for name in anchors), *relationships, *entities]]
        chunk_ids = dict.fromkeys(source[0] for source in sources if source and source[0])
        chunk_ids.update(dict.fromkeys(chunk_id for source in sources for chunk_id in source[1:] if chunk_id))
        ids = list(chunk_ids)[:_MAX_SOURCE_CHUNKS]
        chunks = await self.chunks.get_by_ids(ids) if ids else []
        return {"anchors": anchors, "entities": entities, "relationships": relationships, "paths": [], "actual_depth": 0,
                "chunks": [dict(chunk, chunk_id=chunk_id) for chunk_id, chunk in zip(ids, chunks)
                           if chunk and chunk.get("content", "").strip()]}
