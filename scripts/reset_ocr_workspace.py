"""Reset only the separate OCR_WORKSPACE (dry-run by default; refuses main workspace)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from src.rag.indexer import IndexerConfig, OcrSettings


def _validate_target_workspace(
    requested_workspace: str | None,
    cfg: IndexerConfig,
    ocr_cfg: OcrSettings,
) -> str:
    target = requested_workspace if requested_workspace is not None else ocr_cfg.ocr_workspace
    if target != ocr_cfg.ocr_workspace:
        raise ValueError(
            f"Refusing to reset workspace '{target}': only OCR_WORKSPACE='{ocr_cfg.ocr_workspace}' is allowed."
        )
    if target == cfg.workspace or not target.endswith("_ocr"):
        if target == cfg.workspace:
            raise ValueError(
                f"Refusing to reset '{target}': matches main workspace '{cfg.workspace}'."
            )
    return target


def reset_ocr_workspace(
    cfg: IndexerConfig,
    ocr_cfg: OcrSettings,
    *,
    requested_workspace: str | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    """Inspect or delete only OCR_WORKSPACE disk storage, Neo4j nodes/indexes, and OCR manifest."""
    target_ws = _validate_target_workspace(requested_workspace, cfg, ocr_cfg)
    ws_dir = cfg.working_dir / target_ws
    manifest_path = cfg.processed_dir / "ocr_ingestion_manifest.json"

    ws_files = sorted(p.name for p in ws_dir.iterdir() if p.is_file()) if ws_dir.exists() else []
    ws_bytes = sum(p.stat().st_size for p in ws_dir.iterdir() if p.is_file()) if ws_dir.exists() else 0

    driver = GraphDatabase.driver(
        cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password), connection_timeout=10.0
    )
    try:
        with driver.session(database=cfg.neo4j_database) as session:
            node_count = session.run(f"MATCH (n:`{target_ws}`) RETURN count(n) AS c").single()["c"]
            idx_rows = list(session.run("SHOW INDEXES YIELD name, labelsOrTypes"))
            matching_indexes = [
                row["name"]
                for row in idx_rows
                if target_ws in (row["labelsOrTypes"] or [])
            ]

            if execute:
                if node_count > 0:
                    session.run(f"MATCH (n:`{target_ws}`) DETACH DELETE n")
                for idx_name in matching_indexes:
                    escaped = idx_name.replace("`", "``")
                    session.run(f"DROP INDEX `{escaped}` IF EXISTS")
    finally:
        driver.close()

    manifest_removed = False
    ws_dir_removed = False
    if execute:
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
            ws_dir_removed = True
        if manifest_path.exists():
            manifest_path.unlink()
            manifest_removed = True

    return {
        "mode": "EXECUTE" if execute else "DRY_RUN",
        "target_workspace": target_ws,
        "workspace_dir": str(ws_dir),
        "workspace_files_count": len(ws_files),
        "workspace_files": ws_files,
        "workspace_size_kb": round(ws_bytes / 1024, 1),
        "manifest_exists": manifest_path.exists() or manifest_removed,
        "neo4j_nodes_found": node_count,
        "neo4j_indexes_found": matching_indexes,
        "workspace_dir_removed": ws_dir_removed,
        "manifest_removed": manifest_removed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reset OCR_WORKSPACE only (dry-run by default; pass --execute to delete)."
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Optional workspace check; refuses anything other than OCR_WORKSPACE.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete OCR_WORKSPACE storage, Neo4j label/indexes, and ocr_ingestion_manifest.json.",
    )
    args = parser.parse_args()

    cfg = IndexerConfig.from_env()
    ocr_cfg = OcrSettings.from_env()
    result = reset_ocr_workspace(
        cfg,
        ocr_cfg,
        requested_workspace=args.workspace,
        execute=args.execute,
    )
    print("=== OCR Workspace Reset ===")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
