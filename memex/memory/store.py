"""
memex/memory/store.py — ChromaDB Memory Store
===============================================
The central storage layer for all of memex's memory records.
Wraps ChromaDB to provide a clean, type-safe API.

WHAT CHROMADB DOES:
    ChromaDB is a vector database. For each record we store:
        - An embedding (dense vector) for semantic similarity search
        - A document string (the text that was embedded)
        - Metadata (structured fields: kind, title, files, etc.)
    When you call store.query("session storage"), ChromaDB embeds
    the query and finds the records whose embeddings are most similar.

WHY A WRAPPER (not direct ChromaDB calls):
    - Keeps ChromaDB details out of the rest of the codebase
    - Handles type conversion (our models ↔ ChromaDB's dict format)
    - Makes testing easier — we can mock the store without mocking ChromaDB
    - Provides deduplication: adding the same record twice is a no-op

STORAGE LOCATION:
    All data is stored in <project_root>/.memex/
    ChromaDB creates a sqlite3 file there automatically.
    The .memex/.gitignore file we write during `memex init` prevents
    this from being committed to git.

COLLECTIONS:
    ChromaDB organizes data in "collections" (think: tables).
    We use a single collection named "project_memory" for all record types.
    The 'kind' field in metadata distinguishes decisions/bugs/components.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb                             # Vector database
from chromadb.config import Settings

from memex.config import MemexConfig
from memex.memory.embedder import Embedder
from memex.memory.models import (
    MemoryRecord, Decision, Bug, Component,
    record_from_chroma_result
)

# The single ChromaDB collection name for all records
_COLLECTION_NAME = "project_memory"


class MemoryStore:
    """
    Persistent memory store backed by ChromaDB.

    All interactions with the memory database go through this class.

    Usage:
        store = MemoryStore(db_path=Path(".memex"), config=config)

        # Add a record
        store.add(Decision(id="abc", title="Use Redis", ...))

        # Search by meaning
        results = store.query("session storage", n_results=5)

        # Delete records for a file (when file changes)
        store.delete_by_file("src/auth/session.py")

        # Stats for `memex status`
        stats = store.get_stats()
    """

    def __init__(self, db_path: Path, config: MemexConfig):
        self.db_path = db_path
        self.config = config

        # Create the embedder for converting text to vectors
        self._embedder = Embedder(config=config.embeddings)

        # Initialize ChromaDB in persistent mode.
        # 'allow_reset=True' lets us clear the DB in tests.
        self._chroma = chromadb.PersistentClient(
            path=str(db_path),
            settings=Settings(allow_reset=True)
        )

        # Get or create our collection.
        # get_or_create_collection is idempotent — safe to call every time.
        self._collection = self._chroma.get_or_create_collection(
            name=_COLLECTION_NAME,
            # We use cosine similarity — better than L2 for text embeddings.
            # "cosine" measures angle between vectors, not absolute distance.
            metadata={"hnsw:space": "cosine"}
        )

    # ─────────────────────────────────────────────────────────────────────
    # Write operations
    # ─────────────────────────────────────────────────────────────────────

    def add(self, record: MemoryRecord) -> None:
        """
        Add a memory record to the store.

        If a record with the same ID already exists, this is a no-op
        (deduplication). This is intentional — scanning the same file
        twice should not create duplicate entries.

        The record's text is embedded and stored alongside its metadata
        so it can be retrieved via semantic search.

        Args:
            record: A Decision, Bug, or Component instance.
        """
        # Convert to ChromaDB format (defined in models.py)
        chroma_doc = record.to_chroma_document()

        # Generate the embedding for the document text
        embedding = self._embedder.embed(chroma_doc["document"])

        try:
            # upsert: insert if new, update if exists (same ID)
            # We use upsert rather than add to handle the watch mode case
            # where the same file is re-analyzed after a change.
            self._collection.upsert(
                ids=[chroma_doc["id"]],
                documents=[chroma_doc["document"]],
                metadatas=[chroma_doc["metadata"]],
                embeddings=[embedding],
            )
        except Exception as e:
            # ChromaDB can raise on malformed metadata. Don't crash the scan.
            raise RuntimeError(f"Failed to store record '{record.id}': {e}") from e

    def add_batch(self, records: list[MemoryRecord]) -> None:
        """
        Add multiple records at once. More efficient than calling add() in a loop
        because we can batch the embedding generation.

        Args:
            records: List of Decision, Bug, or Component instances.
        """
        if not records:
            return

        chroma_docs = [r.to_chroma_document() for r in records]

        # Batch embed all documents at once (faster on local model)
        embeddings = self._embedder.embed_batch([d["document"] for d in chroma_docs])

        self._collection.upsert(
            ids=[d["id"] for d in chroma_docs],
            documents=[d["document"] for d in chroma_docs],
            metadatas=[d["metadata"] for d in chroma_docs],
            embeddings=embeddings,
        )

    # ─────────────────────────────────────────────────────────────────────
    # Read / search operations
    # ─────────────────────────────────────────────────────────────────────

    def query(self, text: str, n_results: int = 5) -> list[MemoryRecord]:
        """
        Find the most semantically similar records to the given query text.

        This embeds the query text and does a cosine similarity search
        against all stored embeddings. Returns records ordered by
        relevance (most similar first).

        Args:
            text:      Natural language query (e.g. "authentication flow")
            n_results: Maximum number of results to return.

        Returns:
            List of MemoryRecord instances (Decision / Bug / Component).
        """
        if self._collection.count() == 0:
            return []

        # Embed the query text
        query_embedding = self._embedder.embed(text)

        # Query ChromaDB — returns a dict with lists of results
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        results = []
        # ChromaDB wraps results in an extra list (for batch queries)
        # We only query one at a time, so we take index [0]
        ids = raw.get("ids", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]

        for rec_id, meta in zip(ids, metadatas):
            try:
                record = record_from_chroma_result({"id": rec_id, "metadata": meta})
                results.append(record)
            except Exception:
                # Skip malformed records rather than crashing
                continue

        return results

    def get_all(self, kind: Optional[str] = None) -> list[MemoryRecord]:
        """
        Retrieve all records from the store, optionally filtered by kind.

        Used by:
            - The CLAUDE.md generator (needs all records to build the doc)
            - `memex status` (for counting records)
            - Tests (for asserting deduplication)

        Args:
            kind: Optional filter — "decision", "bug", or "component".

        Returns:
            All matching MemoryRecord instances.
        """
        if self._collection.count() == 0:
            return []

        # Build metadata filter if kind was specified
        where = {"kind": kind} if kind else None

        raw = self._collection.get(
            where=where,
            include=["documents", "metadatas"],
        )

        results = []
        ids = raw.get("ids", [])
        metadatas = raw.get("metadatas", [])

        for rec_id, meta in zip(ids, metadatas):
            try:
                record = record_from_chroma_result({"id": rec_id, "metadata": meta})
                results.append(record)
            except Exception:
                continue

        return results
    

    def delete_by_file(self, file_path: str) -> None:
        """
        Delete all records associated with a specific file path.

        Called by the watcher before re-analyzing a changed file.
        Without this, editing a file would accumulate duplicate records.

        In ChromaDB 1.x, $contains on metadata strings is not supported
        for substring matching. Instead we fetch all records, filter in
        Python, and delete by ID.

        Args:
            file_path: Relative path to the file (as stored in metadata).
        """
        if self._collection.count() == 0:
            return

        try:
            # Fetch all records with their metadata
            raw = self._collection.get(include=["metadatas"])
            ids = raw.get("ids", [])
            metadatas = raw.get("metadatas", [])

            # Find IDs where any file-related metadata field contains the path.
            # We do this in Python because ChromaDB 1.x dropped substring
            # matching on metadata string fields.
            ids_to_delete = []
            for rec_id, meta in zip(ids, metadatas):
                if not meta:
                    continue
                # Check each field that could store file paths
                for field in ["files", "files_affected", "file_path"]:
                    value = meta.get(field, "")
                    if file_path in value:
                        ids_to_delete.append(rec_id)
                        break  # No need to check other fields for this record

            if ids_to_delete:
                self._collection.delete(ids=ids_to_delete)

        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────
    # Stats
    # ─────────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """
        Return counts and metadata for `memex status` command.

        Returns:
            Dict with keys: decisions, bugs, components, total, last_scan.
        """
        total = self._collection.count()

        if total == 0:
            return {"decisions": 0, "bugs": 0, "components": 0, "total": 0}

        # Count by kind using ChromaDB's where filter
        def count_kind(kind: str) -> int:
            try:
                result = self._collection.get(where={"kind": kind}, include=[])
                return len(result.get("ids", []))
            except Exception:
                return 0

        decisions = count_kind("decision")
        bugs = count_kind("bug")
        components = count_kind("component")

        return {
            "decisions": decisions,
            "bugs": bugs,
            "components": components,
            "total": total,
            "last_scan": datetime.now(timezone.utc).isoformat(),
        }

    def reset(self) -> None:
        """
        Clear all records from the store. Used in tests only.

        This is a destructive operation — all memory is lost.
        """
        self._chroma.reset()
        # Recreate the collection after reset
        self._collection = self._chroma.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )