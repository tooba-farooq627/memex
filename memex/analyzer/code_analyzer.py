"""
memex/analyzer/code_analyzer.py — LLM-Powered Code Analyzer
=============================================================
This is the only module in memex that calls an external LLM API.
It analyzes source files to extract Component records — descriptions
of functions, classes, and modules that are worth remembering.

WHAT IT DOES:
    Given a source file, it asks the LLM:
    "What are the most important components in this file and what
    do they do? Return JSON."

    The LLM response is parsed into Component records that get stored
    in ChromaDB. These feed into the CLAUDE.md "Components" section,
    which helps AI assistants understand "PaymentService handles Stripe
    and uses idempotency keys" without having to read the file.

WHY STRUCTURED JSON OUTPUT:
    We prompt the LLM to return only valid JSON (no markdown fences,
    no preamble). This makes parsing reliable. We validate the schema
    with Pydantic before trusting the data.

WHEN IT'S SKIPPED:
    - memex scan --no-llm
    - No API key set for the configured provider
    - File is too large (> 8000 tokens estimated)
    - File has no meaningful content (e.g. just imports)
"""

from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memex.config import MemexConfig
from memex.memory.models import Component
from memex.llm.client import LLMClient


# Approximate token limit for files we send to the LLM.
# A char-to-token ratio of ~4 means 32000 chars ≈ 8000 tokens.
# We don't want to spend too many tokens per file.
_MAX_FILE_CHARS = 32_000

# Minimum lines of code before we bother analyzing a file.
# Files with < 10 lines probably have nothing worth extracting.
_MIN_LINES = 10


class CodeAnalyzer:
    """
    Analyzes source files using an LLM to extract component descriptions.

    Usage:
        analyzer = CodeAnalyzer(config=config)
        components = analyzer.analyze_file(source=code, file_path="auth.py")
    """

    def __init__(self, config: MemexConfig):
        self.config = config
        # LLMClient is our thin LiteLLM wrapper (see llm/client.py)
        self._client = LLMClient(config=config)

    def analyze_file(self, source: str, file_path: str) -> list[Component]:
        """
        Analyze a single source file and return Component records.

        Args:
            source:    Raw source code as a string.
            file_path: Relative path (used in record metadata).

        Returns:
            List of Component records. Empty list if file is too small
            or LLM call fails.
        """
        # Skip files that are too small to be worth analyzing
        lines = source.strip().splitlines()
        if len(lines) < _MIN_LINES:
            return []

        # Truncate very large files to avoid token limit errors
        if len(source) > _MAX_FILE_CHARS:
            source = source[:_MAX_FILE_CHARS] + "\n\n# [file truncated by memex]"

        # Build the prompt
        prompt = _build_analysis_prompt(source=source, file_path=file_path)

        # Call the LLM — this is the only network call in the analyzer
        try:
            raw_response = self._client.complete(prompt=prompt)
        except Exception as e:
            # If the LLM call fails for any reason, return empty rather than crash
            # The scan will continue with annotation-only data for this file
            return []

        # Parse the JSON response into Component records
        return _parse_llm_response(raw_response, file_path=file_path)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_analysis_prompt(source: str, file_path: str) -> str:
    """
    Build the prompt we send to the LLM.

    We ask for JSON output with a specific schema. We include the
    schema in the prompt so the model knows exactly what to produce.

    The system prompt tells the model to be a code analyst, not a
    conversational assistant — this keeps responses tighter.
    """
    return f"""You are a code analysis tool. Analyze the source file below and identify its most important components (classes, functions, modules).

For each component return ONLY a JSON array. No explanation, no markdown, no code fences.

Each object in the array must have exactly these fields:
{{
  "name": "ComponentName",
  "kind": "class" | "function" | "module",
  "description": "One sentence describing what this component does and why it matters",
  "dependencies": ["list", "of", "other", "modules", "or", "classes", "it", "uses"]
}}

Rules:
- Only include components that are meaningful (skip trivial getters/setters)
- Maximum 5 components per file
- description must be under 100 words
- If the file has no meaningful components, return an empty array: []

File: {file_path}

```
{source}
```

JSON array only:"""


# ─────────────────────────────────────────────────────────────────────────────
# Response parser
# ─────────────────────────────────────────────────────────────────────────────

def _parse_llm_response(raw: str, file_path: str) -> list[Component]:
    """
    Parse the LLM's JSON response into Component records.

    The LLM might return slightly malformed JSON (trailing commas,
    markdown fences despite instructions). We handle the most common
    cases gracefully.

    Args:
        raw:       Raw string from the LLM.
        file_path: Used to generate deterministic IDs.

    Returns:
        List of Component records. Empty if parsing fails.
    """
    # Strip potential markdown code fences the model might add anyway
    text = raw.strip()
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = re.sub(r"^```[a-z]*\n?", "", text)
        # Remove closing fence
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract a JSON array from anywhere in the response
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                return []
        else:
            return []

    if not isinstance(data, list):
        return []

    components = []
    now = datetime.now(timezone.utc)

    for item in data:
        if not isinstance(item, dict):
            continue

        name = item.get("name", "").strip()
        kind = item.get("kind", "").strip()
        description = item.get("description", "").strip()
        dependencies = item.get("dependencies", [])

        # Validate required fields
        if not name or not description:
            continue

        # Normalize kind
        if kind not in {"class", "function", "module"}:
            kind = "module"

        # Deterministic ID from file path + component name
        record_id = hashlib.sha256(
            f"{file_path}:{name}".encode()
        ).hexdigest()[:16]

        components.append(Component(
            id=record_id,
            name=name,
            kind=kind,
            file_path=file_path,
            description=description,
            dependencies=[str(d) for d in dependencies if d],
            last_modified=now,
            change_frequency=0,   # Will be updated by git_analyzer if available
        ))

    return components


# Import re here since it's used in _parse_llm_response
import re