"""
memex/memory/ — Memory Store
==============================
This sub-package manages the persistent memory layer: storing,
retrieving, and searching everything memex learns about your project.

    models.py   → Pydantic data models (Decision, Bug, Component)
    embedder.py → Converts text to vectors for semantic search
    store.py    → ChromaDB wrapper: add(), query(), delete(), stats()

The memory store lives in your project's .memex/ directory.
It's a local-first design: no cloud, no account, no API key required
for the storage layer itself.
"""