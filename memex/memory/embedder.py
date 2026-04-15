"""
memex/memory/embedder.py — Text Embedding
==========================================
Converts text into dense vector representations (embeddings) that
allow semantic similarity search in ChromaDB.

WHY EMBEDDINGS:
    Without embeddings, searching the memory store would be keyword-
    based (exact match). With embeddings, you can ask:
        "session storage"
    and find the record titled:
        "Use Redis for auth"
    because the vectors for these are close in semantic space.

TWO BACKENDS:

    1. LOCAL (default) — sentence-transformers
       - Runs entirely on your machine, no API key needed
       - Model is ~80MB, downloaded once to ~/.cache/huggingface/
       - Fast enough for a dev tool (a few hundred ms per file)
       - Uses "all-MiniLM-L6-v2" — a good balance of speed/quality

    2. OPENAI — text-embedding-3-small
       - Higher quality embeddings
       - Requires OPENAI_API_KEY env var
       - Costs ~$0.00002 per 1000 tokens (essentially free)
       - Good for teams that already pay for OpenAI

LAZY LOADING:
    The model is not loaded when the Embedder is created — only when
    the first embed() call happens. This keeps `memex status` and
    other lightweight commands fast.

CACHING:
    We cache embeddings in-memory during a single scan session to avoid
    re-embedding the same text twice (e.g. if a file is unchanged but
    the watcher fires twice due to a save event).
"""

from __future__ import annotations

import os
import hashlib
from typing import Optional

from memex.config import MemexConfig, EmbeddingsConfig


class Embedder:
    """
    Converts text strings to embedding vectors.

    Usage:
        embedder = Embedder(config=config.embeddings)
        vector = embedder.embed("Use Redis for session storage")
        # vector is a list of ~384 floats (local) or ~1536 floats (openai)
    """

    def __init__(self, config: EmbeddingsConfig):
        self.config = config

        # The model is loaded lazily — None until first embed() call
        self._local_model = None
        self._openai_client = None

        # In-memory cache: text_hash → embedding vector
        # Prevents re-embedding identical text during a scan session
        self._cache: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        """
        Convert text to an embedding vector.

        Args:
            text: The text to embed (commit message, code snippet, etc.)

        Returns:
            A list of floats representing the text in vector space.
            All vectors from the same model have the same dimension.
        """
        # Check cache first — same text always produces same vector
        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self.config.backend == "local":
            vector = self._embed_local(text)
        elif self.config.backend == "openai":
            vector = self._embed_openai(text)
        else:
            raise ValueError(f"Unknown embedding backend: {self.config.backend}")

        # Store in cache for this session
        self._cache[cache_key] = vector
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts at once. More efficient than calling embed()
        in a loop because local models can batch on GPU/CPU.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors, in the same order as input.
        """
        if self.config.backend == "local":
            return self._embed_local_batch(texts)
        else:
            # OpenAI doesn't benefit much from manual batching — just loop
            return [self.embed(t) for t in texts]

    # ── Local embedding (sentence-transformers) ───────────────────────────

    def _load_local_model(self):
        """
        Lazily load the sentence-transformers model.

        The model is downloaded once to ~/.cache/huggingface/hub/ on first use.
        Subsequent uses load from cache (fast).

        We import here rather than at module top to keep startup fast for
        commands that don't need embeddings (like `memex status`).
        """
        if self._local_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings.\n"
                    "Install it with: pip install sentence-transformers"
                )
            # Load model — downloads ~80MB on first run
            self._local_model = SentenceTransformer(self.config.local_model)

        return self._local_model

    def _embed_local(self, text: str) -> list[float]:
        """Embed a single text using the local sentence-transformers model."""
        model = self._load_local_model()
        # encode() returns a numpy array — convert to Python list for JSON storage
        vector = model.encode(text, convert_to_numpy=True)
        return vector.tolist()

    def _embed_local_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts efficiently using local model."""
        model = self._load_local_model()
        # Batch encoding is significantly faster than individual calls
        vectors = model.encode(texts, convert_to_numpy=True, batch_size=32)
        return [v.tolist() for v in vectors]

    # ── OpenAI embedding ─────────────────────────────────────────────────

    def _load_openai_client(self):
        """Lazily initialize the OpenAI client."""
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError(
                    "openai package is required for OpenAI embeddings.\n"
                    "Install it with: pip install openai"
                )
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY environment variable not set.\n"
                    "Either set it or switch to backend = 'local' in memex.toml"
                )
            self._openai_client = OpenAI(api_key=api_key)
        return self._openai_client

    def _embed_openai(self, text: str) -> list[float]:
        """Embed a single text using OpenAI's embedding API."""
        client = self._load_openai_client()
        response = client.embeddings.create(
            model=self.config.openai_model,
            input=text,
        )
        return response.data[0].embedding

    def get_dimension(self) -> int:
        """
        Return the vector dimension for the current backend/model.

        This is used by ChromaDB when creating a collection —
        it needs to know the dimension upfront.

        all-MiniLM-L6-v2 → 384 dimensions
        text-embedding-3-small → 1536 dimensions
        """
        dim_map = {
            ("local", "all-MiniLM-L6-v2"): 384,
            ("local", "all-mpnet-base-v2"): 768,
            ("openai", "text-embedding-3-small"): 1536,
            ("openai", "text-embedding-3-large"): 3072,
        }
        key = (self.config.backend, getattr(self.config, f"{self.config.backend}_model"))
        return dim_map.get(key, 384)   # Default to 384 if unknown