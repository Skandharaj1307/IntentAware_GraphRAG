"""Extract PRISM identifiers without an LLM routing step."""

import re

from src.knowledge_graph.entity_registry import (
    canonical_build_name,
    canonical_defect_name,
    canonical_execution_name,
    canonical_requirement_name,
    canonical_testcase_name,
)


_SEPARATOR = r"(?:\s*[-‐‑–—_]\s*|\s+)"
_IDENTIFIER = re.compile(
    rf"(?<![\w-])(?P<prefix>NFR|FR|BR|BUG|EXEC|REQ|TC|B){_SEPARATOR}"
    rf"(?:(?P<module>[A-Z]+){_SEPARATOR})?(?P<number>[0-9]+)(?![\w-])",
    re.IGNORECASE | re.ASCII,
)
_NAMES = {
    "BUG": (canonical_defect_name, 6),
    "EXEC": (canonical_execution_name, 6),
    "TC": (canonical_testcase_name, 6),
    "REQ": (canonical_requirement_name, 4),
    "B": (canonical_build_name, 4),
    "FR": (canonical_requirement_name, 3),
    "NFR": (canonical_requirement_name, 3),
    "BR": (canonical_requirement_name, 3),
}


def extract_entity_names(text: str) -> list[str]:
    """Return unique canonical graph keys in mention order."""
    names = {}
    for match in _IDENTIFIER.finditer(text):
        prefix, module, number = match.groups()
        prefix = prefix.upper()
        if (prefix == "FR") != bool(module):
            continue
        name, width = _NAMES[prefix]
        stem = f"FR-{module.upper()}" if module else prefix
        names[name(f"{stem}-{number.zfill(width)}")] = None
    return list(names)
