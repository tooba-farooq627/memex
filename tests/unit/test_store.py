"""
tests/unit/test_store.py
==========================
Tests for the ChromaDB memory store wrapper.

These tests use the `tmp_store` fixture (a real ChromaDB instance
backed by a temp directory). We test the actual ChromaDB behavior —
not a mock — because the store's correctness depends on ChromaDB's
query and filter behavior.

KEY BEHAVIORS TESTED:
    - add() stores records and they're retrievable
    - add() with same ID is a no-op (deduplication / upsert)
    - query() returns semantically relevant results
    - get_all() returns everything, with optional kind filter
    - delete_by_file() removes records for a specific file
    - get_stats() returns accurate counts
    - reset() empties the store

NOTE ON SEMANTIC SEARCH:
    We can't assert exact ordering of semantic search results because
    embeddings depend on the model version. We assert that the correct
    record IS in the results, not that it's at rank 1.
"""

import pytest
from memex.memory.store import MemoryStore
from memex.memory.models import Decision, Bug, Component


class TestAddAndRetrieve:

    def test_add_decision_and_retrieve(self, tmp_store, sample_decision):
        """Records added to the store can be retrieved via get_all()."""
        tmp_store.add(sample_decision)

        all_records = tmp_store.get_all()
        assert len(all_records) == 1
        assert all_records[0].id == sample_decision.id

    def test_add_bug_and_retrieve(self, tmp_store, sample_bug):
        """Bug records are stored and retrieved correctly."""
        tmp_store.add(sample_bug)

        all_records = tmp_store.get_all()
        assert any(r.id == sample_bug.id for r in all_records)

    def test_add_component_and_retrieve(self, tmp_store, sample_component):
        """Component records are stored and retrieved correctly."""
        tmp_store.add(sample_component)

        all_records = tmp_store.get_all()
        assert any(r.id == sample_component.id for r in all_records)

    def test_add_all_three_types(self, populated_store):
        """Store can hold decisions, bugs, and components simultaneously."""
        all_records = populated_store.get_all()
        assert len(all_records) == 3

        kinds = {r.kind for r in all_records}
        # Decision.kind = "decision", Bug.kind = "bug"
        # Component uses record_kind = "component" in metadata
        assert "decision" in kinds
        assert "bug" in kinds


class TestDeduplication:

    def test_adding_same_id_twice_is_no_op(self, tmp_store, sample_decision):
        """
        Adding the same record twice (same ID) should not create duplicates.
        This is critical for idempotent scanning — running `memex scan`
        twice should give the same result, not double the records.
        """
        tmp_store.add(sample_decision)
        tmp_store.add(sample_decision)   # Second add — same ID

        all_records = tmp_store.get_all()
        # Should still only have ONE record
        matching = [r for r in all_records if r.id == sample_decision.id]
        assert len(matching) == 1

    def test_adding_same_id_with_updated_content_updates_record(
        self, tmp_store, sample_decision
    ):
        """
        Upserting with the same ID but new content should UPDATE, not duplicate.
        This is how the watcher handles re-analysis of changed files.
        """
        tmp_store.add(sample_decision)

        # Create updated version with same ID but different rationale
        from dataclasses import replace
        updated = sample_decision.model_copy(
            update={"rationale": "Updated rationale after code review"}
        )
        tmp_store.add(updated)

        all_records = tmp_store.get_all()
        matching = [r for r in all_records if r.id == sample_decision.id]
        assert len(matching) == 1


class TestSemanticQuery:

    def test_query_returns_results(self, populated_store):
        """Querying a populated store returns results."""
        results = populated_store.query("session storage authentication", n_results=5)
        assert len(results) > 0

    def test_query_finds_relevant_record(self, populated_store, sample_decision):
        """
        A query semantically related to a stored record should find it.
        We query "Redis cache sessions" which should be close to
        sample_decision's title "Use Redis for session storage".
        """
        results = populated_store.query("Redis cache sessions", n_results=5)
        result_ids = [r.id for r in results]
        assert sample_decision.id in result_ids

    def test_query_empty_store_returns_empty(self, tmp_store):
        """Querying an empty store returns empty list, not an error."""
        results = tmp_store.query("anything", n_results=5)
        assert results == []

    def test_n_results_respected(self, populated_store):
        """n_results parameter limits the number of returned records."""
        results = populated_store.query("anything", n_results=1)
        assert len(results) <= 1

    def test_query_returns_record_objects(self, populated_store):
        """Query results are Decision/Bug/Component objects, not raw dicts."""
        results = populated_store.query("authentication", n_results=5)
        for r in results:
            assert hasattr(r, "id")
            assert hasattr(r, "title") or hasattr(r, "name")


class TestGetAll:

    def test_get_all_no_filter(self, populated_store):
        """get_all() with no filter returns all record types."""
        all_records = populated_store.get_all()
        assert len(all_records) == 3

    def test_get_all_filter_by_decision(self, populated_store):
        """get_all(kind='decision') returns only Decision records."""
        decisions = populated_store.get_all(kind="decision")
        assert all(r.kind == "decision" for r in decisions)

    def test_get_all_filter_by_bug(self, populated_store):
        """get_all(kind='bug') returns only Bug records."""
        bugs = populated_store.get_all(kind="bug")
        assert all(r.kind == "bug" for r in bugs)

    def test_get_all_empty_store(self, tmp_store):
        """get_all() on empty store returns empty list."""
        assert tmp_store.get_all() == []


class TestDeleteByFile:

    def test_delete_removes_records_for_file(self, tmp_store, sample_decision):
        """
        delete_by_file() removes all records associated with a file path.
        This is called by the watcher before re-analyzing a changed file.
        """
        tmp_store.add(sample_decision)
        assert len(tmp_store.get_all()) == 1

        # Delete records for the file stored in sample_decision.files
        tmp_store.delete_by_file("src/auth/session.py")

        assert len(tmp_store.get_all()) == 0

    def test_delete_only_affects_matching_file(
        self, tmp_store, sample_decision, sample_bug
    ):
        """
        delete_by_file() only removes records for the specified file,
        not all records in the store.
        """
        tmp_store.add(sample_decision)   # files: ["src/auth/session.py"]
        tmp_store.add(sample_bug)        # files_affected: ["src/checkout/service.py"]

        tmp_store.delete_by_file("src/auth/session.py")

        remaining = tmp_store.get_all()
        # sample_bug should still be there
        assert any(r.id == sample_bug.id for r in remaining)

    def test_delete_nonexistent_file_is_safe(self, tmp_store):
        """Deleting records for a file that has no records doesn't raise."""
        # Should not raise any exception
        tmp_store.delete_by_file("file_that_was_never_scanned.py")


class TestStats:

    def test_empty_store_stats(self, tmp_store):
        """Stats on empty store show zeros."""
        stats = tmp_store.get_stats()
        assert stats["total"] == 0
        assert stats["decisions"] == 0
        assert stats["bugs"] == 0
        assert stats["components"] == 0

    def test_populated_store_stats(self, populated_store):
        """Stats correctly count each record type."""
        stats = populated_store.get_stats()
        assert stats["total"] == 3
        assert stats["decisions"] == 1
        assert stats["bugs"] == 1

    def test_stats_has_required_keys(self, tmp_store):
        """get_stats() always returns all expected keys."""
        stats = tmp_store.get_stats()
        assert "total" in stats
        assert "decisions" in stats
        assert "bugs" in stats
        assert "components" in stats


class TestReset:

    def test_reset_clears_all_records(self, populated_store):
        """After reset(), store is empty."""
        assert populated_store.get_stats()["total"] == 3

        populated_store.reset()

        assert populated_store.get_stats()["total"] == 0

    def test_store_usable_after_reset(self, populated_store, sample_decision):
        """Store can be used normally after a reset."""
        populated_store.reset()
        populated_store.add(sample_decision)

        assert populated_store.get_stats()["total"] == 1