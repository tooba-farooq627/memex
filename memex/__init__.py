"""
memex — AI Codebase Memory Layer
=================================
This is the root package initializer for memex.

When someone does `import memex` or `from memex import ...`, Python
runs this file first. We expose the version and a brief description
so other tools (like PyPI, IDEs, and our own CLI) can read them.

Package structure recap:
    memex/
    ├── cli.py              ← Typer CLI: all user-facing commands
    ├── config.py           ← Pydantic settings, reads memex.toml
    ├── watcher.py          ← Watchdog file system daemon
    ├── analyzer/           ← Code, git, and annotation analysis
    ├── memory/             ← ChromaDB store + embeddings
    ├── generator/          ← Renders CLAUDE.md / AGENTS.md
    ├── injector/           ← Shell hook that prepends context
    └── llm/                ← LiteLLM wrapper (Claude/GPT/Ollama)
"""

__version__ = "0.1.0"
__description__ = "Give your AI coding tools long-term project memory"
__author__ = "Tooba Farooq"
__license__ = "MIT"