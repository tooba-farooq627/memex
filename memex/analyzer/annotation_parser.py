"""
memex/analyzer/annotation_parser.py — Inline Annotation Parser
================================================================
Parses structured @memex: comments that developers write directly
in their source code. These are the highest-quality memories because
a human wrote them intentionally.

SUPPORTED COMMENT STYLES:
    Python / Shell / Ruby:
        # @memex: decision: Use Redis for sessions
        # rationale: Postgres was too slow for sub-10ms reads
        # alternatives: JWT (rejected: can't invalidate)

    JavaScript / TypeScript / Go / Rust / Java / C:
        // @memex: bug: Race condition in checkout
        // root_cause: Two concurrent reads of stock count
        // fix: Added SELECT FOR UPDATE
        // risk: high

    SQL:
        -- @memex: decision: Partition orders table by month
        -- rationale: Query time dropped from 4s to 80ms

ANNOTATION TYPES:
    decision  → An architectural or technical choice worth remembering
    bug       → A bug that was fixed and could recur

HOW PARSING WORKS:
    1. Find a line containing "@memex: <type>: <title>"
    2. Collect subsequent comment lines that contain known field names
       (rationale:, alternatives:, root_cause:, fix:, risk:)
    3. Stop when we hit a non-comment line or a new @memex: block
    4. Build a Decision or Bug record from the collected fields
"""

from __future__ import annotations

import re
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

from memex.memory.models import Decision, Bug


# ─────────────────────────────────────────────────────────────────────────────
# Regex patterns
# ─────────────────────────────────────────────────────────────────────────────

# Matches the comment character(s) at the start of a line.
# Groups: (comment_prefix) (content)
# Handles: #, //, --, /* (the last one is less common but supported)
_COMMENT_LINE_RE = re.compile(
    r"^\s*(?P<prefix>#|//|--|/\*)\s*(?P<content>.*)$"
)

# Matches the @memex: annotation trigger.
# Example: "# @memex: decision: Use Redis for sessions"
# Groups: (type) (title)
_ANNOTATION_RE = re.compile(
    r"@memex:\s*(?P<type>decision|bug)\s*:\s*(?P<title>.+)",
    re.IGNORECASE
)

# Known continuation field names and what they map to
_FIELD_PATTERNS = {
    "rationale":    re.compile(r"^rationale\s*:\s*(.+)", re.IGNORECASE),
    "alternatives": re.compile(r"^alternatives\s*:\s*(.+)", re.IGNORECASE),
    "root_cause":   re.compile(r"^root_cause\s*:\s*(.+)", re.IGNORECASE),
    "fix":          re.compile(r"^fix\s*:\s*(.+)", re.IGNORECASE),
    "risk":         re.compile(r"^risk\s*:\s*(.+)", re.IGNORECASE),
}

# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def parse_annotations(
    source: str,
    file_path: str,
) -> list[Union[Decision, Bug]]:
    """
    Parse all @memex: annotations from a source file's content.

    Args:
        source:    The raw text content of a source file.
        file_path: Relative path to the file (stored in the record).

    Returns:
        A list of Decision and Bug records found in this file.
        Returns an empty list if no annotations are found.
    """
    results = []
    lines = source.splitlines()
    i = 0

    while i < len(lines):
        line = lines[i]

        # Check if this line is a comment line at all
        comment_match = _COMMENT_LINE_RE.match(line)
        if not comment_match:
            i += 1
            continue

        content = comment_match.group("content").strip()

        # Check if this comment line contains an @memex: trigger
        annotation_match = _ANNOTATION_RE.match(content)
        if not annotation_match:
            i += 1
            continue

        # Found an annotation! Extract the type and title
        ann_type = annotation_match.group("type").lower()
        title = annotation_match.group("title").strip()

        # Now collect continuation lines (subsequent comment lines
        # that contain field: value pairs)
        fields = {}
        j = i + 1
        while j < len(lines):
            next_line = lines[j]
            next_comment = _COMMENT_LINE_RE.match(next_line)

            # Stop if this line is NOT a comment (end of annotation block)
            if not next_comment:
                break

            next_content = next_comment.group("content").strip()

            # Stop if we hit another @memex: block
            if _ANNOTATION_RE.match(next_content):
                break

            # Try to match field patterns
            matched_field = False
            for field_name, pattern in _FIELD_PATTERNS.items():
                field_match = pattern.match(next_content)
                if field_match:
                    fields[field_name] = field_match.group(1).strip()
                    matched_field = True
                    break

            # If this comment line doesn't match any known field, stop collecting
            if not matched_field and next_content:
                break

            j += 1

        # Build the appropriate record type
        record = _build_record(
            ann_type=ann_type,
            title=title,
            fields=fields,
            file_path=file_path,
            line_number=i + 1,
        )
        if record is not None:
            results.append(record)

        # Advance past the annotation block we just processed
        i = j

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_record(
    ann_type: str,
    title: str,
    fields: dict[str, str],
    file_path: str,
    line_number: int,
) -> Union[Decision, Bug, None]:
    """
    Build a Decision or Bug record from parsed annotation data.

    We generate a deterministic ID from the file path + title so that
    if you scan the same file twice, you get the same ID — enabling
    deduplication in the memory store.
    """

    # Deterministic ID: hash of (file_path + title) so re-scanning
    # doesn't create duplicate entries in ChromaDB
    record_id = hashlib.sha256(
        f"{file_path}:{title}".encode()
    ).hexdigest()[:16]

    now = datetime.now(timezone.utc)

    if ann_type == "decision":
        # Parse alternatives: can be comma-separated
        alternatives_raw = fields.get("alternatives", "")
        alternatives = [
            a.strip() for a in alternatives_raw.split(",")
            if a.strip()
        ] if alternatives_raw else []

        return Decision(
            id=record_id,
            title=title,
            rationale=fields.get("rationale", ""),
            alternatives=alternatives,
            files=[file_path],
            commit=None,        # Will be filled in by git_analyzer if possible
            created_at=now,
        )

    elif ann_type == "bug":
        # Normalize risk level
        raw_risk = fields.get("risk", "medium").lower()
        risk = raw_risk if raw_risk in {"high", "medium", "low"} else "medium"

        return Bug(
            id=record_id,
            title=title,
            root_cause=fields.get("root_cause", ""),
            fix_summary=fields.get("fix", ""),
            files_affected=[file_path],
            commit_fixed=None,
            recurrence_risk=risk,
            created_at=now,
        )

    # Unknown type — shouldn't happen given the regex, but be safe
    return None