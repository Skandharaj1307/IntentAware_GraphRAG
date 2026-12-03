"""Entry point for Option B screenshot OCR ingestion into OCR_WORKSPACE."""

from __future__ import annotations

import argparse
import asyncio
import json
from statistics import median

from src.knowledge_graph.kg_builder import build_ocr_custom_kg, load_processed_ocr_chunks
from src.knowledge_graph.validator import print_ocr_validation_summary
from src.rag.indexer import IndexerConfig, OcrSettings, ingest_ocr, verify_ocr_workspace


async def _run(args: argparse.Namespace) -> int:
    cfg = IndexerConfig.from_env()
    ocr_cfg = OcrSettings.from_env()
    if args.batch_size is not None:
        cfg.ingestion_batch_size = args.batch_size

    if args.rebuild:
        from scripts.reset_ocr_workspace import reset_ocr_workspace

        print(f"=== Rebuilding OCR workspace '{ocr_cfg.ocr_workspace}' ===", flush=True)
        reset_ocr_workspace(cfg, ocr_cfg, execute=True)

    print(
        f"=== Building OCR Chunks ({'Full 14,000' if args.full else 'Pilot 500-defect closure'}) ===",
        flush=True,
    )
    artifacts = build_ocr_custom_kg(pilot=not args.full, count_tokens=True)
    print_ocr_validation_summary(artifacts.ocr_validation)

    all_chunks = load_processed_ocr_chunks(artifacts.processed_dir)
    toks = [c.get("token_count") or 0 for c in all_chunks]
    print(
        f"OCR chunk tokens: count={len(all_chunks)}, min={min(toks)}, "
        f"median={median(toks):.1f}, max={max(toks)}, "
        f"over_{artifacts.max_seq_len}={len(artifacts.chunks_over_token_limit)}",
        flush=True,
    )

    print(f"\n=== Ingesting OCR Chunks into '{ocr_cfg.ocr_workspace}' ===", flush=True)
    ingest_stats = await ingest_ocr(
        cfg,
        ocr_cfg=ocr_cfg,
        force_rebuild=args.rebuild,
        dry_run=args.dry_run,
    )
    print("OCR ingestion summary:", json.dumps(ingest_stats, indent=2), flush=True)

    if not args.dry_run:
        verify = verify_ocr_workspace(cfg, ocr_cfg)
        print("\n=== OCR Workspace Verification ===", flush=True)
        print(json.dumps(verify, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest screenshot OCR chunks into OCR_WORKSPACE.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Ingest all 14,000 OCR records (default is 500-defect pilot closure).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Reset OCR_WORKSPACE and rebuild OCR ingestion from scratch (never touches main workspace).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override INGESTION_BATCH_SIZE from .env.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print batch plan and validation counts without embedding or writing to storage.",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
