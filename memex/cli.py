"""
memex/cli.py — Command Line Interface
=======================================
This is the entry point for everything the user types in their terminal.
It uses Typer, which wraps Click, to define commands declaratively.

ALL user-facing commands live here:
    memex init      → scaffold .memex/ and memex.toml in a project
    memex scan      → one-time full repo analysis + CLAUDE.md generation
    memex watch     → daemon: watch for changes and keep CLAUDE.md fresh
    memex status    → show memory store stats
    memex query     → search memory by natural language

WHY TYPER:
    - Commands are just Python functions with type-annotated args
    - --help text is auto-generated from docstrings and type hints
    - Rich integration gives colored output, progress bars, tables
    - Testing is easy via typer.testing.CliRunner (see tests/)

HOW IT CONNECTS TO OTHER MODULES:
    cli.py → config.py       (load settings)
    cli.py → analyzer/       (run analysis pipeline)
    cli.py → memory/store.py (read/write memory)
    cli.py → generator/      (render CLAUDE.md)
    cli.py → watcher.py      (start file system daemon)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import typer                              # CLI framework
from rich import print as rprint         # Colored terminal output
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

# Import our own modules
from memex.config import load_config, get_default_config_toml
from memex.memory.store import MemoryStore
from memex.analyzer.code_analyzer import CodeAnalyzer
from memex.analyzer.git_analyzer import GitAnalyzer
from memex.analyzer.annotation_parser import parse_annotations
from memex.generator.claude_md import ClaudeMdGenerator
from memex.generator.agents_md import AgentsMdGenerator
from memex.watcher import Watcher

# The main Typer app object. Every @app.command() function below
# becomes a subcommand (e.g. `memex init`, `memex scan`).
app = typer.Typer(
    name="memex",
    help="Give your AI coding tools long-term project memory.",
    no_args_is_help=True,        # Show help when called with no args
    add_completion=False,        # Disable shell completion for simplicity
)

# Rich console for pretty output (respects NO_COLOR env var automatically)
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Helper: resolve the project root
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_root(path: Optional[Path]) -> Path:
    """
    Return the project root to operate on.

    If the user passes --path, use that. Otherwise use the current
    working directory. This lets users run memex from anywhere:
        memex scan --path /path/to/my/project
        cd /path/to/my/project && memex scan
    """
    return Path(path).resolve() if path else Path.cwd()


def _require_initialized(root: Path) -> None:
    """
    Check that `memex init` has been run in this project.
    Exits with a friendly error if .memex/ doesn't exist yet.
    """
    if not (root / ".memex").exists():
        rprint(f"[red]Error:[/red] No .memex/ folder found in {root}")
        rprint("Run [bold]memex init[/bold] first to set up this project.")
        raise typer.Exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Command: memex init
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def init(
    path: Optional[Path] = typer.Option(
        None, "--path", "-p",
        help="Project root to initialize (default: current directory)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-initialize even if .memex/ already exists"
    ),
):
    """
    Initialize memex in a project.

    Creates a .memex/ folder (the memory database) and a memex.toml
    starter config. Safe to run multiple times — won't overwrite existing
    config unless --force is passed.
    """
    root = _resolve_root(path)

    # Check if already initialized
    memex_dir = root / ".memex"
    if memex_dir.exists() and not force:
        rprint(f"[yellow]Already initialized.[/yellow] ({memex_dir})")
        rprint("Use [bold]--force[/bold] to reinitialize.")
        return

    # Create the .memex/ directory — this is where ChromaDB stores its data
    memex_dir.mkdir(exist_ok=True)

    # Write a .gitignore inside .memex/ so users don't accidentally commit
    # the vector database (it's large and project-specific)
    gitignore = memex_dir / ".gitignore"
    gitignore.write_text("# memex vector database — do not commit\n*\n")

    # Write starter memex.toml if it doesn't exist yet
    config_path = root / "memex.toml"
    if not config_path.exists() or force:
        config_path.write_text(get_default_config_toml())
        rprint(f"[green]Created[/green] memex.toml")
    else:
        rprint(f"[dim]Skipped[/dim] memex.toml (already exists)")

    rprint(Panel(
        f"[bold green]memex initialized![/bold green]\n\n"
        f"Next step: run [bold]memex scan[/bold] to analyze your project\n"
        f"then check [bold]CLAUDE.md[/bold] at your project root.",
        title="✓ Done",
        border_style="green"
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Command: memex scan
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def scan(
    path: Optional[Path] = typer.Option(
        None, "--path", "-p",
        help="Project root to scan (default: current directory)"
    ),
    no_llm: bool = typer.Option(
        False, "--no-llm",
        help="Skip LLM analysis (annotation-only mode, no API key needed)"
    ),
):
    """
    Perform a full one-time scan of the project.

    Reads all source files, git history, and inline @memex: annotations.
    Populates the memory store, then generates CLAUDE.md and AGENTS.md.

    This is the main command. Run it once when you first set up memex,
    then use `memex watch` to keep things updated automatically.
    """
    root = _resolve_root(path)
    _require_initialized(root)

    config = load_config(root)
    store = MemoryStore(db_path=root / ".memex", config=config)

    rprint(f"\n[bold]Scanning[/bold] {root}\n")

    # ── Step 1: Parse all @memex: annotations from source files ──────────────
    # Annotations are the most reliable source of truth — the developer wrote
    # them intentionally. We always parse these, even in --no-llm mode.
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        task = progress.add_task("Scanning annotations...", total=None)

        all_annotations = []
        for file_path in _iter_source_files(root, config):
            try:
                source = file_path.read_text(encoding="utf-8", errors="ignore")
                annotations = parse_annotations(source, file_path=str(file_path.relative_to(root)))
                all_annotations.extend(annotations)
            except Exception as e:
                # Don't crash the whole scan on a single bad file
                console.print(f"[dim]Warning: could not read {file_path}: {e}[/dim]")

        progress.update(task, description=f"Found {len(all_annotations)} annotations")

    rprint(f"  [green]✓[/green] Annotations: {len(all_annotations)} found")

    # Store all parsed annotations in ChromaDB
    for annotation in all_annotations:
        store.add(annotation)

    # ── Step 2: Analyze git history for bug fix patterns ─────────────────────
    # Look at commit messages for "fix:", "hotfix:", "closes #N" patterns and
    # automatically create Bug memory records from them.
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("Reading git history...", total=None)
        git = GitAnalyzer(repo_path=root, config=config)
        git_bugs = git.extract_bug_fixes()
        git_components = git.get_high_churn_files()

    rprint(f"  [green]✓[/green] Git history: {len(git_bugs)} bug fixes, {len(git_components)} hot files")

    for bug in git_bugs:
        store.add(bug)

    # ── Step 3: LLM-powered code analysis (skipped with --no-llm) ────────────
    if not no_llm:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
            task = progress.add_task("Analyzing code with LLM...", total=None)
            analyzer = CodeAnalyzer(config=config)
            components = []
            for file_path in _iter_source_files(root, config):
                try:
                    source = file_path.read_text(encoding="utf-8", errors="ignore")
                    file_components = analyzer.analyze_file(
                        source=source,
                        file_path=str(file_path.relative_to(root))
                    )
                    components.extend(file_components)
                except Exception as e:
                    console.print(f"[dim]Warning: LLM analysis failed for {file_path}: {e}[/dim]")

        rprint(f"  [green]✓[/green] Components analyzed: {len(components)}")
        for comp in components:
            store.add(comp)
    else:
        rprint(f"  [dim]⏭  LLM analysis skipped (--no-llm)[/dim]")

    # ── Step 4: Generate CLAUDE.md and AGENTS.md ─────────────────────────────
    claude_gen = ClaudeMdGenerator(store=store, config=config)
    claude_md_content = claude_gen.generate(project_root=root)
    claude_md_path = root / config.output.claude_md_path
    claude_md_path.write_text(claude_md_content, encoding="utf-8")

    agents_gen = AgentsMdGenerator(store=store, config=config)
    agents_md_content = agents_gen.generate(project_root=root)
    agents_md_path = root / config.output.agents_md_path
    agents_md_path.write_text(agents_md_content, encoding="utf-8")

    rprint(f"\n[bold green]✓ Scan complete![/bold green]")
    rprint(f"  → [bold]{config.output.claude_md_path}[/bold] written ({len(claude_md_content)} chars)")
    rprint(f"  → [bold]{config.output.agents_md_path}[/bold] written")
    rprint(f"\nPaste or reference [bold]CLAUDE.md[/bold] in your AI tool before asking questions.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Command: memex watch
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def watch(
    path: Optional[Path] = typer.Option(
        None, "--path", "-p",
        help="Project root to watch (default: current directory)"
    ),
):
    """
    Start the file system watcher (daemon mode).

    Runs continuously in the background. When you save a file, memex
    re-analyzes it and regenerates CLAUDE.md automatically.

    Stop with Ctrl+C.
    """
    root = _resolve_root(path)
    _require_initialized(root)

    config = load_config(root)
    store = MemoryStore(db_path=root / ".memex", config=config)

    rprint(Panel(
        f"[bold]Watching[/bold] {root}\n\n"
        f"memex will regenerate [bold]CLAUDE.md[/bold] whenever you save a file.\n"
        f"Press [bold]Ctrl+C[/bold] to stop.",
        title="👁  memex watch",
        border_style="blue"
    ))

    # The Watcher class (watcher.py) handles the actual file system events.
    # It calls back into the scan pipeline on each file change.
    watcher = Watcher(repo_path=root, store=store, config=config)

    try:
        watcher.start()    # Blocks here — runs the watchdog observer loop
    except KeyboardInterrupt:
        watcher.stop()
        rprint("\n[dim]Watcher stopped.[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Command: memex status
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def status(
    path: Optional[Path] = typer.Option(
        None, "--path", "-p",
        help="Project root to check (default: current directory)"
    ),
):
    """
    Show the current state of the memory store.

    Displays record counts by type, the last scan time, and a summary
    of what CLAUDE.md currently contains.
    """
    root = _resolve_root(path)
    _require_initialized(root)

    config = load_config(root)
    store = MemoryStore(db_path=root / ".memex", config=config)

    stats = store.get_stats()

    # Build a Rich table for clean terminal output
    table = Table(title="memex status", show_header=True, header_style="bold")
    table.add_column("Category", style="bold")
    table.add_column("Count", justify="right")

    table.add_row("Decisions", str(stats.get("decisions", 0)))
    table.add_row("Bug records", str(stats.get("bugs", 0)))
    table.add_row("Components", str(stats.get("components", 0)))
    table.add_row("[bold]Total records[/bold]", str(stats.get("total", 0)))

    console.print(table)

    # Show when the last scan ran
    last_scan = stats.get("last_scan")
    if last_scan:
        rprint(f"\n  Last scan: [dim]{last_scan}[/dim]")

    # Show CLAUDE.md status
    claude_path = root / config.output.claude_md_path
    if claude_path.exists():
        size = claude_path.stat().st_size
        rprint(f"  CLAUDE.md: [green]exists[/green] ({size:,} bytes)")
    else:
        rprint(f"  CLAUDE.md: [yellow]not yet generated[/yellow] — run [bold]memex scan[/bold]")


# ─────────────────────────────────────────────────────────────────────────────
# Command: memex query
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def query(
    question: str = typer.Argument(..., help="Natural language question to search memory"),
    path: Optional[Path] = typer.Option(
        None, "--path", "-p",
        help="Project root (default: current directory)"
    ),
    top_k: int = typer.Option(
        5, "--top", "-k",
        help="How many results to return"
    ),
):
    """
    Search the memory store by natural language.

    Examples:
        memex query "how does authentication work"
        memex query "payment race conditions" --top 3
        memex query "why did we choose Redis"
    """
    root = _resolve_root(path)
    _require_initialized(root)

    config = load_config(root)
    store = MemoryStore(db_path=root / ".memex", config=config)

    # Semantic search: the query is embedded and compared against all records
    results = store.query(question, n_results=top_k)

    if not results:
        rprint(f"[yellow]No results found for:[/yellow] {question}")
        rprint("Try running [bold]memex scan[/bold] first to populate the memory store.")
        return

    rprint(f"\n[bold]Results for:[/bold] \"{question}\"\n")

    for i, record in enumerate(results, 1):
        kind_color = {"decision": "blue", "bug": "red", "component": "green"}.get(record.kind, "white")
        rprint(f"[{kind_color}]{i}. [{record.kind.upper()}][/{kind_color}] [bold]{record.title}[/bold]")

        # Show the most relevant field for each type
        if hasattr(record, "rationale") and record.rationale:
            rprint(f"   [dim]Rationale:[/dim] {record.rationale[:120]}...")
        elif hasattr(record, "root_cause") and record.root_cause:
            rprint(f"   [dim]Root cause:[/dim] {record.root_cause[:120]}...")
        elif hasattr(record, "description") and record.description:
            rprint(f"   [dim]{record.description[:120]}...[/dim]")

        if hasattr(record, "files") and record.files:
            rprint(f"   [dim]Files:[/dim] {', '.join(record.files[:3])}")
        rprint()


# ─────────────────────────────────────────────────────────────────────────────
# Helper: iterate source files respecting ignore patterns
# ─────────────────────────────────────────────────────────────────────────────

def _iter_source_files(root: Path, config):
    """
    Walk the project directory and yield files that should be analyzed.

    Skips:
        - Files matching any pattern in config.scan.ignore
        - Files smaller than config.scan.min_file_size
        - Files not in config.scan.supported_extensions
        - The .memex/ directory itself
    """
    import fnmatch

    ignore_patterns = config.scan.ignore
    supported_exts = set(config.scan.supported_extensions)
    min_size = config.scan.min_file_size

    for file_path in root.rglob("*"):
        # Only process files, not directories
        if not file_path.is_file():
            continue

        # Get path relative to root for pattern matching
        rel_path = str(file_path.relative_to(root))

        # Check against each ignore pattern
        skip = False
        for pattern in ignore_patterns:
            if fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(file_path.name, pattern):
                skip = True
                break
            # Also skip if any parent directory matches the pattern
            if any(fnmatch.fnmatch(part, pattern) for part in file_path.parts):
                skip = True
                break
        if skip:
            continue

        # Check file extension
        if file_path.suffix not in supported_exts:
            continue

        # Check file size
        try:
            if file_path.stat().st_size < min_size:
                continue
        except OSError:
            continue

        yield file_path


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — called when the user types `memex` in their terminal
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """
    This function is registered as the console_scripts entry point
    in pyproject.toml:

        [project.scripts]
        memex = "memex.cli:main"

    So when the user runs `memex`, Python calls this function, which
    hands off to Typer's app runner.
    """
    app()


if __name__ == "__main__":
    main()