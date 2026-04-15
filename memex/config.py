"""
memex/config.py — Configuration Management
============================================
This module is responsible for reading and validating the user's
`memex.toml` configuration file using Pydantic v2 settings.

HOW IT WORKS:
    1. The user places a `memex.toml` file in their project root.
    2. When any memex command runs, it calls `load_config(path)`.
    3. Pydantic validates every field and raises a clear error if
       something is missing or has the wrong type.
    4. The resulting `MemexConfig` object is passed around the app
       so every module reads settings from one place.

WHY PYDANTIC:
    - Free validation with readable error messages (e.g. "provider
      must be one of: anthropic, openai, ollama, gemini")
    - Type hints mean your IDE autocompletes config fields
    - Easy to add defaults so minimal config still works

EXAMPLE memex.toml:
    [memex]
    provider = "anthropic"
    model = "claude-sonnet-4-20250514"

    [memex.embeddings]
    backend = "local"

    [memex.scan]
    git_history_depth = 200
"""

from __future__ import annotations

import tomllib                          # Built into Python 3.11+ — reads TOML files
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field  # Pydantic v2 for validation


# ─────────────────────────────────────────────────────────────────────────────
# Sub-configuration models
# Each nested [section] in memex.toml maps to one of these classes.
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingsConfig(BaseModel):
    """
    Controls how memex converts text into vectors for semantic search.

    'local'  → uses sentence-transformers (no API key, runs on your machine)
    'openai' → uses text-embedding-3-small (requires OPENAI_API_KEY env var)
    """

    # 'local' is the default — works with zero API keys, good for private repos
    backend: Literal["local", "openai"] = "local"

    # The local sentence-transformers model to use.
    # all-MiniLM-L6-v2 is ~80MB and fast. For higher quality: all-mpnet-base-v2
    local_model: str = "all-MiniLM-L6-v2"

    # OpenAI embedding model — only used when backend = "openai"
    openai_model: str = "text-embedding-3-small"


class ScanConfig(BaseModel):
    """
    Controls what gets scanned and how deep the analysis goes.
    """

    # Folders and file patterns to skip entirely during scanning.
    # These are glob-style patterns matched against relative paths.
    ignore: list[str] = Field(default_factory=lambda: [
        "node_modules", ".git", "dist", "build",
        "__pycache__", ".venv", "venv",
        "*.lock", "*.min.js", "*.min.css",
        "*.pyc", "*.egg-info",
    ])

    # How many git commits to read backwards from HEAD.
    # 200 is enough to catch most recurring bug patterns without being slow.
    git_history_depth: int = 200

    # Files smaller than this (in bytes) are skipped — avoids wasting LLM
    # tokens analyzing tiny __init__.py files or single-line configs.
    min_file_size: int = 100

    # File extensions memex will analyze.
    # Extend this list if your project uses less common languages.
    supported_extensions: list[str] = Field(default_factory=lambda: [
        ".py", ".js", ".ts", ".tsx", ".jsx",
        ".go", ".rs", ".java", ".rb", ".php",
        ".c", ".cpp", ".h", ".cs",
    ])


class OutputConfig(BaseModel):
    """
    Controls where generated memory files are written and how large they are.
    """

    # Path (relative to project root) where CLAUDE.md is written.
    # Keeping it at the root means Cursor and Claude Code pick it up automatically.
    claude_md_path: str = "CLAUDE.md"

    # Path for AGENTS.md — the OpenAI Assistants / agents format version.
    agents_md_path: str = "AGENTS.md"

    # Max tokens in the generated CLAUDE.md.
    # 4000 fits comfortably in any modern AI context window without eating up
    # too much of the budget for actual code questions.
    max_context_tokens: int = 4000


class MemexConfig(BaseModel):
    """
    Root configuration object. Maps to the [memex] section in memex.toml.

    All sub-configs have sensible defaults so the minimal valid memex.toml is:

        [memex]
        provider = "anthropic"
    """

    # Which LLM provider to use for the analysis step (generating descriptions,
    # extracting decisions from code, summarizing components).
    provider: Literal["anthropic", "openai", "ollama", "gemini"] = "anthropic"

    # The specific model to call. Defaults vary per provider.
    # anthropic → claude-sonnet-4-20250514
    # openai    → gpt-4o-mini
    # ollama    → llama3
    model: str = "claude-sonnet-4-20250514"

    # Nested config sections — Pydantic instantiates these automatically
    # using the defaults above if the user didn't provide them in toml.
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    scan: ScanConfig = Field(default_factory=ScanConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


# ─────────────────────────────────────────────────────────────────────────────
# Public API — the function the rest of the app calls
# ─────────────────────────────────────────────────────────────────────────────

def load_config(project_root: Path) -> MemexConfig:
    """
    Load and validate memex.toml from the given project root.

    If no memex.toml exists, returns a MemexConfig with all defaults.
    This means `memex init` + `memex scan` works with zero config.

    Args:
        project_root: The root directory of the project being analyzed.
                      Usually the current working directory.

    Returns:
        A validated MemexConfig object.

    Raises:
        pydantic.ValidationError: If memex.toml has invalid values.
        ValueError: If the TOML file is malformed (bad syntax).
    """

    config_path = project_root / "memex.toml"

    # No config file? Return defaults. This is intentional — zero-config UX.
    if not config_path.exists():
        return MemexConfig()

    # tomllib requires binary mode ("rb") — it's stricter than toml libraries
    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    # The TOML structure is { "memex": { "provider": ..., "embeddings": {...} } }
    # We grab the inner dict and let Pydantic validate it.
    memex_section = raw.get("memex", {})

    # Pydantic will raise ValidationError with clear messages if anything is wrong,
    # e.g. "provider: Input should be 'anthropic', 'openai', 'ollama' or 'gemini'"
    return MemexConfig(**memex_section)


def get_default_config_toml() -> str:
    """
    Returns the content of a starter memex.toml that `memex init` writes
    to new projects. Every option is commented out with its default shown,
    so users can uncomment and edit what they need.
    """
    return '''\
[memex]
# Which LLM provider to use for analysis
# Options: anthropic, openai, ollama, gemini
provider = "anthropic"
model = "claude-sonnet-4-20250514"

[memex.embeddings]
# Use "local" for no API key required (recommended for private repos)
# Use "openai" for higher accuracy (requires OPENAI_API_KEY)
backend = "local"
local_model = "all-MiniLM-L6-v2"

[memex.scan]
# Files/folders to skip during scanning
ignore = ["node_modules", ".git", "dist", "build", "__pycache__", ".venv"]
# How many git commits to read back for history analysis
git_history_depth = 200
# Min file size in bytes — tiny files are skipped
min_file_size = 100

[memex.output]
# Where to write the generated context files (relative to project root)
claude_md_path = "CLAUDE.md"
agents_md_path = "AGENTS.md"
# Max tokens in generated CLAUDE.md (keeps it inside AI context windows)
max_context_tokens = 4000
'''