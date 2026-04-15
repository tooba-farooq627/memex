"""
memex/analyzer/ — Code Analysis Pipeline
==========================================
This sub-package contains three analyzers, each responsible for a
different source of truth about your project:

    annotation_parser.py
        Reads @memex: inline comments from source code.
        These are manually written by the developer — the highest
        quality signal. Works with zero LLM calls.

    git_analyzer.py
        Reads git commit history to find:
        - Bug fix commits (commit messages with "fix:", "closes #N")
        - High-churn files (lots of changes = high risk area)
        Requires GitPython. No LLM calls.

    code_analyzer.py
        Uses the LLM to analyze source files and extract:
        - Component descriptions
        - Architecture summaries
        This is the only analyzer that calls an external API.
        Can be skipped with --no-llm flag.

All three analyzers produce records (Decision, Bug, Component) that
are then stored in the ChromaDB memory store via memory/store.py.
"""