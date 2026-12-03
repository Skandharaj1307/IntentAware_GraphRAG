"""Live diagnostic verification for the remote Ollama endpoint via src.llm.endpoint."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any

from transformers import AutoTokenizer

from src.llm.endpoint import OllamaEndpoint, OllamaUnavailableError


def _count_tokens_local(text: str) -> int | None:
    """Count tokens using locally cached BGE-M3 tokenizer if available (no network)."""
    try:
        tok = AutoTokenizer.from_pretrained("BAAI/bge-m3", local_files_only=True)
        return len(tok.encode(text, add_special_tokens=False))
    except Exception:
        return None


def _build_long_context_prompt(canary_code: str, warehouse_id: str, target_words: int = 6200) -> str:
    """Build an ~8,000-token prompt with a unique fact near the start and diverse numbered filler."""
    header = (
        "PRISM ERP Audit Dossier — Historical Control Ledger.\n"
        f"IMPORTANT RECORD AT START OF FILE: For warehouse {warehouse_id}, the verified audit "
        f"authorization code is {canary_code}. Record this exact code before reading the rest of the archive.\n\n"
    )
    sections: list[str] = [header]
    words = len(header.split())
    idx = 1
    while words < target_words:
        block = (
            f"[Archive Entry #{idx:04d}] Module=InventoryBatch | FiscalPeriod=2025-Q{(idx % 4) + 1} | "
            f"LedgerCheckpoint=CHK-{10000 + idx} | Reconciliation note: automated cycle count confirmed "
            f"standard bin locations, pallet transfers, barcode scans, and dock scheduling remained within "
            f"routine operational tolerance without exception codes or escalation flags.\n"
        )
        sections.append(block)
        words += len(block.split())
        idx += 1

    footer = (
        f"\nEnd of archive ({idx - 1} entries). Based strictly on the IMPORTANT RECORD AT START OF FILE, "
        f"return JSON with the warehouse ID and the exact audit authorization code."
    )
    sections.append(footer)
    return "".join(sections)


async def run_checks() -> int:
    endpoint = OllamaEndpoint()
    settings = endpoint.settings
    print("=== PRISM Stage 1 Endpoint Check ===")
    print(f"Endpoint:          {'configured' if settings.host else 'missing'}")
    print(f"Target model:      {settings.model}")
    print(f"num_ctx:           {settings.num_ctx}")
    print(f"timeout_seconds:   {settings.timeout_seconds}")
    print(f"cache_dir:         {settings.cache_dir}")

    # 1. List models and confirm configured OLLAMA_MODEL exists
    t0 = time.perf_counter()
    models = await endpoint.list_models()
    list_dt = time.perf_counter() - t0
    print(f"\n[1/3] Model inventory ({list_dt:.2f}s): {models}")
    if settings.model not in models:
        print(
            f"[FAIL] Configured OLLAMA_MODEL={settings.model!r} was not found on the endpoint.",
            file=sys.stderr,
        )
        return 1
    print(f"[PASS] Confirmed model {settings.model!r} is available.")

    # 2. Structured-output call (JSON schema) + latency measurement
    structured_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ready", "error"]},
            "model_role": {"type": "string"},
            "three_plus_four": {"type": "integer"},
        },
        "required": ["status", "model_role", "three_plus_four"],
        "additionalProperties": False,
    }
    messages_struct = [
        {
            "role": "system",
            "content": "You are a verification assistant. Respond strictly matching the requested JSON schema.",
        },
        {
            "role": "user",
            "content": "Set status='ready', model_role='prism_endpoint', and three_plus_four to the sum of 3 + 4.",
        },
    ]
    t1 = time.perf_counter()
    raw_struct = await endpoint.chat(
        messages_struct,
        schema=structured_schema,
        prompt_version="check_struct_v1",
        use_cache=False,
    )
    struct_dt = time.perf_counter() - t1
    parsed_struct = json.loads(raw_struct)
    print(f"\n[2/3] Structured JSON call ({struct_dt:.2f}s): {json.dumps(parsed_struct)}")
    if parsed_struct.get("status") != "ready" or parsed_struct.get("three_plus_four") != 7:
        print(f"[FAIL] Unexpected structured output payload: {parsed_struct}", file=sys.stderr)
        return 1
    print("[PASS] Structured JSON schema output validated.")

    # 3. Long-context (~8,000+ tokens) recall test with canary fact at the start
    canary_code = "COBALT-FALCON-7429"
    warehouse_id = "W-904"
    long_prompt = _build_long_context_prompt(canary_code=canary_code, warehouse_id=warehouse_id, target_words=6200)
    bge_tokens = _count_tokens_local(long_prompt)
    word_count = len(long_prompt.split())
    char_count = len(long_prompt)

    needle_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "warehouse": {"type": "string"},
            "authorization_code": {"type": "string"},
        },
        "required": ["warehouse", "authorization_code"],
        "additionalProperties": False,
    }
    messages_long = [
        {
            "role": "system",
            "content": "Extract the exact fact from the beginning of the user's archive and return valid JSON.",
        },
        {"role": "user", "content": long_prompt},
    ]

    print(
        f"\n[3/3] Long-context prompt built: words={word_count:,}, chars={char_count:,}, "
        f"bge_m3_tokens={bge_tokens if bge_tokens is not None else 'n/a'} (target ~8,000+ tokens; fact at char ~90)"
    )
    t2 = time.perf_counter()
    raw_long = await endpoint.chat(
        messages_long,
        schema=needle_schema,
        prompt_version="check_long_ctx_v1",
        num_ctx=settings.num_ctx,
        use_cache=False,
    )
    long_dt = time.perf_counter() - t2
    parsed_long = json.loads(raw_long)
    print(f"[3/3] Long-context response ({long_dt:.2f}s): {json.dumps(parsed_long)}")

    if parsed_long.get("authorization_code") != canary_code or parsed_long.get("warehouse") != warehouse_id:
        print(
            f"[FAIL] Long-context needle mismatch — num_ctx={settings.num_ctx} may be truncating! "
            f"Expected ({warehouse_id}, {canary_code}), got {parsed_long}",
            file=sys.stderr,
        )
        return 1

    print(
        f"[PASS] Canary fact near start survived full ~{bge_tokens or word_count}-token prompt "
        f"(num_ctx={settings.num_ctx} verified not silently truncating)."
    )
    return 0


def main() -> int:
    try:
        return asyncio.run(run_checks())
    except OllamaUnavailableError:
        print("[ERROR] Ollama is unavailable. Check that Kaggle is running and OLLAMA_HOST is current.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
