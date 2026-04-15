"""
tests/unit/test_annotation_parser.py
======================================
Unit tests for the annotation parser.

These tests are entirely self-contained — no file system, no git,
no LLM, no ChromaDB. Just string input → record output.

TEST STRATEGY:
    We test each annotation type, each comment style, edge cases
    (malformed annotations, unknown fields, multi-line), and
    that the parser produces stable deterministic IDs.
"""

import pytest
from memex.analyzer.annotation_parser import parse_annotations
from memex.memory.models import Decision, Bug


# ─────────────────────────────────────────────────────────────────────────────
# Decision annotations
# ─────────────────────────────────────────────────────────────────────────────

class TestDecisionAnnotations:

    def test_parses_basic_decision(self):
        """The simplest possible @memex: decision: annotation."""
        code = "# @memex: decision: Use Redis for sessions\n"
        results = parse_annotations(code, file_path="app.py")

        assert len(results) == 1
        assert isinstance(results[0], Decision)
        assert results[0].title == "Use Redis for sessions"

    def test_parses_decision_with_rationale(self):
        """Rationale field is picked up from the next comment line."""
        code = (
            "# @memex: decision: Use Redis for sessions\n"
            "# rationale: Postgres was too slow for sub-10ms reads\n"
        )
        results = parse_annotations(code, file_path="app.py")

        assert len(results) == 1
        assert results[0].rationale == "Postgres was too slow for sub-10ms reads"

    def test_parses_decision_with_alternatives(self):
        """Alternatives are split on comma and stored as a list."""
        code = (
            "# @memex: decision: Use Redis for sessions\n"
            "# rationale: Speed\n"
            "# alternatives: JWT, Memcached, Cookie store\n"
        )
        results = parse_annotations(code, file_path="app.py")

        assert results[0].alternatives == ["JWT", "Memcached", "Cookie store"]

    def test_decision_file_path_stored(self):
        """The file_path argument is stored in the record's files list."""
        code = "# @memex: decision: Use Redis\n"
        results = parse_annotations(code, file_path="src/auth/session.py")

        assert "src/auth/session.py" in results[0].files

    def test_decision_id_is_deterministic(self):
        """
        The same annotation in the same file always produces the same ID.
        This is critical for deduplication — scanning twice shouldn't
        double-store records.
        """
        code = "# @memex: decision: Use Redis for sessions\n"

        results_first = parse_annotations(code, file_path="app.py")
        results_second = parse_annotations(code, file_path="app.py")

        assert results_first[0].id == results_second[0].id

    def test_different_files_produce_different_ids(self):
        """Same annotation text in different files gets different IDs."""
        code = "# @memex: decision: Use Redis for sessions\n"

        result_a = parse_annotations(code, file_path="module_a.py")
        result_b = parse_annotations(code, file_path="module_b.py")

        assert result_a[0].id != result_b[0].id


# ─────────────────────────────────────────────────────────────────────────────
# Bug annotations
# ─────────────────────────────────────────────────────────────────────────────

class TestBugAnnotations:

    def test_parses_basic_bug(self):
        code = "# @memex: bug: Race condition in checkout\n"
        results = parse_annotations(code, file_path="checkout.py")

        assert len(results) == 1
        assert isinstance(results[0], Bug)
        assert results[0].title == "Race condition in checkout"

    def test_parses_bug_with_all_fields(self):
        """All bug fields parsed correctly."""
        code = (
            "# @memex: bug: Token not expiring\n"
            "# root_cause: exp claim not validated\n"
            "# fix: Added explicit exp check\n"
            "# risk: high\n"
        )
        results = parse_annotations(code, file_path="auth.py")

        bug = results[0]
        assert bug.root_cause == "exp claim not validated"
        assert bug.fix_summary == "Added explicit exp check"
        assert bug.recurrence_risk == "high"

    def test_risk_defaults_to_medium(self):
        """When risk is not specified, default to medium."""
        code = "# @memex: bug: Some bug\n"
        results = parse_annotations(code, file_path="app.py")
        assert results[0].recurrence_risk == "medium"

    def test_risk_normalized_to_valid_value(self):
        """Invalid risk values are coerced to 'medium'."""
        code = (
            "# @memex: bug: Some bug\n"
            "# risk: CRITICAL\n"   # Not a valid value
        )
        results = parse_annotations(code, file_path="app.py")
        assert results[0].recurrence_risk == "medium"

    def test_valid_risk_values(self):
        """All three valid risk levels are accepted."""
        for risk in ("high", "medium", "low"):
            code = f"# @memex: bug: Some bug\n# risk: {risk}\n"
            results = parse_annotations(code, file_path="app.py")
            assert results[0].recurrence_risk == risk


# ─────────────────────────────────────────────────────────────────────────────
# Comment style detection
# ─────────────────────────────────────────────────────────────────────────────

class TestCommentStyles:

    def test_python_hash_comments(self):
        """# style comments (Python, Ruby, Shell)"""
        code = "# @memex: decision: Use hash comments\n"
        results = parse_annotations(code, file_path="app.py")
        assert len(results) == 1

    def test_javascript_double_slash(self):
        """// style comments (JS, TS, Go, Rust, Java, C)"""
        code = "// @memex: decision: Use double-slash comments\n"
        results = parse_annotations(code, file_path="app.js")
        assert len(results) == 1

    def test_sql_double_dash(self):
        """-- style comments (SQL)"""
        code = "-- @memex: decision: Use SQL double-dash\n"
        results = parse_annotations(code, file_path="schema.sql")
        assert len(results) == 1

    def test_annotation_with_leading_whitespace(self):
        """Annotations indented inside a function/class still parse."""
        code = (
            "class MyClass:\n"
            "    def method(self):\n"
            "        # @memex: decision: Use strategy pattern here\n"
            "        pass\n"
        )
        results = parse_annotations(code, file_path="app.py")
        assert len(results) == 1
        assert results[0].title == "Use strategy pattern here"


# ─────────────────────────────────────────────────────────────────────────────
# Multiple annotations per file
# ─────────────────────────────────────────────────────────────────────────────

class TestMultipleAnnotations:

    def test_parses_multiple_annotations(self):
        """Multiple @memex: blocks in one file all get parsed."""
        code = (
            "# @memex: decision: Use Redis\n"
            "# rationale: Speed\n"
            "\n"
            "# Regular comment — should be ignored\n"
            "\n"
            "# @memex: bug: Cache invalidation bug\n"
            "# root_cause: TTL not set on write\n"
        )
        results = parse_annotations(code, file_path="cache.py")

        assert len(results) == 2
        titles = {r.title for r in results}
        assert "Use Redis" in titles
        assert "Cache invalidation bug" in titles

    def test_decision_and_bug_in_same_file(self):
        """Mix of decisions and bugs in the same file."""
        code = (
            "# @memex: decision: Use Stripe\n"
            "# @memex: bug: Double charge on retry\n"
        )
        results = parse_annotations(code, file_path="payments.py")

        kinds = {r.kind for r in results}
        assert "decision" in kinds
        assert "bug" in kinds

    def test_second_annotation_not_contaminated_by_first(self):
        """The fields of annotation 2 don't bleed into annotation 1."""
        code = (
            "# @memex: decision: Use Redis\n"
            "# rationale: First rationale\n"
            "\n"
            "# @memex: decision: Use Postgres for main DB\n"
            "# rationale: Second rationale\n"
        )
        results = parse_annotations(code, file_path="db.py")

        assert len(results) == 2
        # Find by title
        redis = next(r for r in results if "Redis" in r.title)
        pg = next(r for r in results if "Postgres" in r.title)
        assert redis.rationale == "First rationale"
        assert pg.rationale == "Second rationale"


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases — nothing should crash
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_empty_file(self):
        """Empty source produces no results, no error."""
        assert parse_annotations("", file_path="empty.py") == []

    def test_no_annotations(self):
        """Normal comments without @memex: produce no results."""
        code = (
            "# This is a regular comment\n"
            "# TODO: fix this later\n"
            "def foo(): pass\n"
        )
        assert parse_annotations(code, file_path="foo.py") == []

    def test_annotation_with_no_title(self):
        """
        An @memex: line with no title after the type should be handled
        gracefully (either skipped or given an empty title).
        """
        code = "# @memex: decision:\n"
        # Should not raise — result is either empty or has empty title
        results = parse_annotations(code, file_path="app.py")
        # We consider this invalid and skip it
        # The parser requires a non-empty title

    def test_case_insensitive_type(self):
        """@memex: DECISION: and @memex: Bug: are both recognized."""
        code = "# @memex: DECISION: Use uppercase type\n"
        results = parse_annotations(code, file_path="app.py")
        assert len(results) == 1

    def test_unicode_in_annotation(self):
        """Unicode characters in titles/rationale don't crash the parser."""
        code = "# @memex: decision: Use UTF-8 encoding (supports émojis 🎉)\n"
        results = parse_annotations(code, file_path="unicode.py")
        assert len(results) == 1
        assert "UTF-8" in results[0].title

    def test_annotation_at_end_of_file_no_newline(self):
        """File ending with annotation (no trailing newline) still parses."""
        code = "# @memex: decision: Last line annotation"  # No \n at end
        results = parse_annotations(code, file_path="app.py")
        assert len(results) == 1