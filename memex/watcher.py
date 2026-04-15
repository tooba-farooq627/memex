"""
memex/watcher.py — File System Watcher (Daemon Mode)
======================================================
This module runs `memex watch` — a background daemon that watches
your project for file changes and automatically re-analyzes changed
files and regenerates CLAUDE.md.

HOW IT WORKS:
    1. We start a Watchdog Observer that monitors the project directory.
    2. When a file changes, the OS fires an event (inotify on Linux,
       FSEvents on macOS, ReadDirectoryChangesW on Windows).
    3. Our EventHandler receives that event.
    4. We DEBOUNCE: if 5 files change in 0.5s (e.g. git checkout),
       we wait for things to settle before running analysis once,
       not 5 times.
    5. We re-analyze only the changed file (fast), then regenerate
       CLAUDE.md with the updated memory store.

WHY WATCHDOG:
    - Same API across macOS, Linux, Windows
    - Uses the OS's native file watching mechanism (efficient, not polling)
    - Well-maintained, widely used in tools like pytest-watch and Flask

DEBOUNCING EXPLAINED:
    Without debouncing, saving a file triggers analysis immediately.
    If you do git pull and 50 files change, you'd trigger 50 analyses
    in parallel. Debouncing means: "wait until no new events arrive
    for N seconds, THEN run analysis once."
"""

from __future__ import annotations

import time
import threading
from pathlib import Path
from typing import Set

from watchdog.observers import Observer            # Cross-platform file watcher
from watchdog.events import (
    FileSystemEventHandler,
    FileModifiedEvent,
    FileCreatedEvent,
    FileMovedEvent,
)
from rich import print as rprint

from memex.config import MemexConfig
from memex.memory.store import MemoryStore
from memex.analyzer.annotation_parser import parse_annotations
from memex.analyzer.code_analyzer import CodeAnalyzer
from memex.generator.claude_md import ClaudeMdGenerator
from memex.generator.agents_md import AgentsMdGenerator


# How long (seconds) to wait after the last file change before analyzing.
# 1.5s means: "if nothing new changed in the last 1.5 seconds, run analysis."
DEBOUNCE_DELAY = 1.5


class _MemexEventHandler(FileSystemEventHandler):
    """
    Handles raw file system events from Watchdog and queues changed
    files for debounced analysis.

    This class inherits from FileSystemEventHandler and overrides
    the on_modified / on_created / on_moved methods. Watchdog calls
    these methods automatically when files change.

    We don't analyze files directly here — that would cause multiple
    analyses to fire in parallel. Instead we:
        1. Add the changed file path to a pending set
        2. Reset a debounce timer
        3. When the timer fires with no new events, the Watcher
           processes all pending paths at once
    """

    def __init__(self, watcher: "Watcher"):
        super().__init__()
        self.watcher = watcher               # Reference back to parent Watcher
        self._pending: Set[Path] = set()     # Files waiting to be analyzed
        self._timer: threading.Timer | None = None  # Debounce timer
        self._lock = threading.Lock()        # Thread-safe access to _pending

    def _schedule(self, path: Path) -> None:
        """
        Add a path to the pending set and reset the debounce timer.

        This is called from Watchdog's background thread, so we use
        a lock to prevent race conditions with the timer callback.
        """
        with self._lock:
            self._pending.add(path)

            # Cancel the existing timer if one is running.
            # This "resets the clock" on every new file change.
            if self._timer is not None:
                self._timer.cancel()

            # Start a new timer. When DEBOUNCE_DELAY seconds pass without
            # another call to _schedule, _flush_pending() will run.
            self._timer = threading.Timer(DEBOUNCE_DELAY, self._flush_pending)
            self._timer.daemon = True
            self._timer.start()

    def _flush_pending(self) -> None:
        """
        Called by the debounce timer after things settle.
        Drains the pending set and triggers analysis for each file.
        """
        with self._lock:
            # Grab and clear the pending set atomically
            paths = set(self._pending)
            self._pending.clear()
            self._timer = None

        if paths:
            rprint(f"\n[dim]Changes detected in {len(paths)} file(s)...[/dim]")
            self.watcher.handle_changes(paths)

    def _should_process(self, path_str: str) -> bool:
        """
        Quick filter: should we bother analyzing this file at all?

        We skip:
            - Generated files (CLAUDE.md, AGENTS.md) to avoid infinite loops
            - The .memex/ database directory
            - Non-source files (images, binaries, etc.)
            - Temporary editor files (e.g. vim's .swp files)
        """
        path = Path(path_str)

        # Avoid re-processing our own output files — that would loop forever
        if path.name in {"CLAUDE.md", "AGENTS.md"}:
            return False

        # Skip the memory database directory
        if ".memex" in path.parts:
            return False

        # Skip hidden files and temp files
        if path.name.startswith(".") or path.name.endswith(".swp"):
            return False

        # Only process known source file types
        source_exts = {
            ".py", ".js", ".ts", ".tsx", ".jsx",
            ".go", ".rs", ".java", ".rb", ".php",
        }
        return path.suffix in source_exts

    # ── Watchdog event handlers ───────────────────────────────────────────

    def on_modified(self, event: FileModifiedEvent) -> None:
        """Called when a file is saved/modified."""
        if not event.is_directory and self._should_process(event.src_path):
            self._schedule(Path(event.src_path))

    def on_created(self, event: FileCreatedEvent) -> None:
        """Called when a new file is created (e.g. you create a new module)."""
        if not event.is_directory and self._should_process(event.src_path):
            self._schedule(Path(event.src_path))

    def on_moved(self, event: FileMovedEvent) -> None:
        """Called when a file is renamed/moved (analyze the destination)."""
        if not event.is_directory and self._should_process(event.dest_path):
            self._schedule(Path(event.dest_path))


class Watcher:
    """
    The main watcher class. Owns the Watchdog Observer and the
    analysis pipeline for incremental updates.

    Usage:
        watcher = Watcher(repo_path=Path("."), store=store, config=config)
        watcher.start()   # blocks until Ctrl+C
        watcher.stop()    # call in KeyboardInterrupt handler
    """

    def __init__(self, repo_path: Path, store: MemoryStore, config: MemexConfig):
        self.repo_path = repo_path
        self.store = store
        self.config = config

        # Create the Watchdog observer (uses OS-native file watching)
        self._observer = Observer()

        # Our custom event handler (debounces + filters events)
        self._handler = _MemexEventHandler(watcher=self)

        # Schedule the handler to watch the entire project directory recursively
        self._observer.schedule(
            self._handler,
            path=str(repo_path),
            recursive=True
        )

    def start(self) -> None:
        """
        Start the observer. This blocks the calling thread.

        The Watchdog observer runs its own background thread for
        watching. We block here with a simple while loop so the
        process stays alive.
        """
        self._observer.start()
        rprint(f"[dim]Observer started for {self.repo_path}[/dim]")

        try:
            while self._observer.is_alive():
                time.sleep(0.5)   # Sleep to avoid burning CPU in the wait loop
        finally:
            self._observer.stop()
            self._observer.join()

    def stop(self) -> None:
        """Signal the observer to stop. Call from a KeyboardInterrupt handler."""
        self._observer.stop()

    def handle_changes(self, paths: Set[Path]) -> None:
        """
        Analyze a set of changed files and regenerate CLAUDE.md.

        This runs in the debounce timer thread (not the main thread),
        so it should not do anything that's not thread-safe. ChromaDB
        and our file writes are safe.

        Args:
            paths: Set of absolute paths to files that changed.
        """
        # ── Re-analyze each changed file ─────────────────────────────────

        for file_path in paths:
            if not file_path.exists():
                # File was deleted — remove its records from the store
                rel_path = str(file_path.relative_to(self.repo_path))
                self.store.delete_by_file(rel_path)
                rprint(f"[dim]  Removed records for deleted file: {rel_path}[/dim]")
                continue

            rel_path = str(file_path.relative_to(self.repo_path))

            try:
                source = file_path.read_text(encoding="utf-8", errors="ignore")

                # Step 1: Always re-parse annotations (fast, no LLM)
                annotations = parse_annotations(source, file_path=rel_path)

                # Remove old records for this file before adding new ones
                # (prevents duplicate entries when a file is re-analyzed)
                self.store.delete_by_file(rel_path)

                for annotation in annotations:
                    self.store.add(annotation)

                # Step 2: LLM re-analysis (only if not in no-llm mode)
                # We check for an API key as a proxy for whether LLM is available
                if _has_api_key(self.config):
                    analyzer = CodeAnalyzer(config=self.config)
                    components = analyzer.analyze_file(source=source, file_path=rel_path)
                    for comp in components:
                        self.store.add(comp)

                rprint(f"  [green]✓[/green] {rel_path} ({len(annotations)} annotations)")

            except Exception as e:
                # Never crash the watcher on a single bad file
                rprint(f"  [yellow]Warning:[/yellow] Failed to analyze {rel_path}: {e}")

        # ── Regenerate CLAUDE.md and AGENTS.md ───────────────────────────

        try:
            claude_gen = ClaudeMdGenerator(store=self.store, config=self.config)
            content = claude_gen.generate(project_root=self.repo_path)
            (self.repo_path / self.config.output.claude_md_path).write_text(content, encoding="utf-8")

            agents_gen = AgentsMdGenerator(store=self.store, config=self.config)
            agents_content = agents_gen.generate(project_root=self.repo_path)
            (self.repo_path / self.config.output.agents_md_path).write_text(agents_content, encoding="utf-8")

            rprint(f"  [bold green]↺ CLAUDE.md regenerated[/bold green]")

        except Exception as e:
            rprint(f"  [red]Error regenerating CLAUDE.md:[/red] {e}")


def _has_api_key(config: MemexConfig) -> bool:
    """
    Check whether the user has set an API key for their configured provider.
    Used to decide whether to run LLM-powered analysis during watch.

    Returns True if a key is present, False if we should run annotation-only.
    """
    import os
    key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GOOGLE_API_KEY",
        "ollama": None,          # Ollama is local — no key needed
    }
    env_var = key_map.get(config.provider)
    if env_var is None:
        return True              # Ollama always available
    return bool(os.environ.get(env_var))