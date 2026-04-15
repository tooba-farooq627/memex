"""
tests/integration/test_cli.py
================================
Integration tests for all CLI commands.

Uses Typer's CliRunner which simulates terminal invocations without
actually spawning a subprocess. This lets us test CLI behavior
(exit codes, output text, file creation) in a clean, fast way.

LLM CALLS ARE MOCKED:
    All tests in this file use unittest.mock to prevent real LLM API
    calls. We test CLI behavior, not LLM output quality.

WHAT WE TEST:
    memex init   → Creates .memex/ and memex.toml
    memex scan   → Runs analysis pipeline, writes CLAUDE.md
    memex status → Shows record counts
    memex query  → Searches memory and prints results
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from typer.testing import CliRunner

from memex.cli import app

# CliRunner simulates terminal input/output without a real terminal
runner = CliRunner()


# ─────────────────────────────────────────────────────────────────────────────
# memex init
# ─────────────────────────────────────────────────────────────────────────────

class TestInitCommand:

    def test_init_creates_memex_dir(self, tmp_path):
        """memex init creates the .memex/ directory."""
        result = runner.invoke(app, ["init", "--path", str(tmp_path)])

        assert result.exit_code == 0
        assert (tmp_path / ".memex").exists()
        assert (tmp_path / ".memex").is_dir()

    def test_init_creates_memex_toml(self, tmp_path):
        """memex init creates a memex.toml starter config."""
        runner.invoke(app, ["init", "--path", str(tmp_path)])

        assert (tmp_path / "memex.toml").exists()

    def test_init_writes_gitignore_in_memex_dir(self, tmp_path):
        """
        .memex/.gitignore is created so the vector database isn't
        accidentally committed to git.
        """
        runner.invoke(app, ["init", "--path", str(tmp_path)])

        gitignore = tmp_path / ".memex" / ".gitignore"
        assert gitignore.exists()

    def test_init_does_not_overwrite_existing_toml(self, tmp_path):
        """
        Running init twice does not overwrite an existing memex.toml.
        Developers customize this file — we must not blow away their changes.
        """
        # Write a custom toml
        custom_toml = tmp_path / "memex.toml"
        custom_toml.write_text('[memex]\nprovider = "ollama"\n')

        runner.invoke(app, ["init", "--path", str(tmp_path)])

        # Custom content should be unchanged
        content = custom_toml.read_text()
        assert 'provider = "ollama"' in content

    def test_init_force_overwrites_toml(self, tmp_path):
        """--force flag allows re-initialization, overwriting existing config."""
        custom_toml = tmp_path / "memex.toml"
        custom_toml.write_text('[memex]\nprovider = "ollama"\n')

        runner.invoke(app, ["init", "--path", str(tmp_path), "--force"])

        # After force, the default template should be there
        content = custom_toml.read_text()
        assert "anthropic" in content   # Default provider in template

    def test_init_outputs_success_message(self, tmp_path):
        """memex init prints a confirmation message."""
        result = runner.invoke(app, ["init", "--path", str(tmp_path)])

        assert "initialized" in result.output.lower() or "done" in result.output.lower()

    def test_init_already_initialized_warning(self, tmp_path):
        """Second init without --force shows a warning, not an error."""
        runner.invoke(app, ["init", "--path", str(tmp_path)])
        result = runner.invoke(app, ["init", "--path", str(tmp_path)])

        assert result.exit_code == 0    # Should not error
        assert "already" in result.output.lower()


# ─────────────────────────────────────────────────────────────────────────────
# memex scan
# ─────────────────────────────────────────────────────────────────────────────

class TestScanCommand:

    def test_scan_requires_init_first(self, tmp_path):
        """memex scan exits with error if .memex/ doesn't exist yet."""
        result = runner.invoke(app, ["scan", "--path", str(tmp_path)])

        assert result.exit_code != 0
        assert "memex init" in result.output

    def test_scan_creates_claude_md(self, fake_repo, sample_config):
        """
        After a successful scan, CLAUDE.md is written to the project root.
        We mock the LLM call so no real API request is made.
        """
        # First initialize
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        with patch("memex.analyzer.code_analyzer.LLMClient") as mock_llm:
            mock_llm.return_value.complete.return_value = "[]"
            result = runner.invoke(app, [
                "scan",
                "--path", str(fake_repo),
                "--no-llm"   # Skip LLM entirely for this test
            ])

        assert result.exit_code == 0
        assert (fake_repo / "CLAUDE.md").exists()

    def test_scan_creates_agents_md(self, fake_repo):
        """memex scan also creates AGENTS.md."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        assert (fake_repo / "AGENTS.md").exists()

    def test_scan_nollm_flag_skips_llm(self, fake_repo):
        """
        --no-llm flag prevents any LLM API calls.
        We verify this by asserting LLMClient is never instantiated.
        """
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        with patch("memex.analyzer.code_analyzer.LLMClient") as mock_llm:
            runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])
            mock_llm.assert_not_called()

    def test_scan_processes_annotations(self, fake_repo):
        """
        The fake_repo has @memex: annotations in auth.py and payments.py.
        After scanning with --no-llm, those annotations should be in CLAUDE.md.
        """
        runner.invoke(app, ["init", "--path", str(fake_repo)])
        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        claude_md = (fake_repo / "CLAUDE.md").read_text()
        # The fake_repo has "Use JWT for stateless auth" decision
        assert "JWT" in claude_md

    def test_scan_outputs_summary(self, fake_repo):
        """memex scan prints a summary of what it found."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        result = runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        # Should mention annotations or scan results
        output_lower = result.output.lower()
        assert "annotation" in output_lower or "scan" in output_lower or "✓" in result.output


# ─────────────────────────────────────────────────────────────────────────────
# memex status
# ─────────────────────────────────────────────────────────────────────────────

class TestStatusCommand:

    def test_status_requires_init(self, tmp_path):
        """memex status exits with error if not initialized."""
        result = runner.invoke(app, ["status", "--path", str(tmp_path)])
        assert result.exit_code != 0

    def test_status_shows_record_counts(self, fake_repo):
        """After scanning, status shows how many records are stored."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])
        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        result = runner.invoke(app, ["status", "--path", str(fake_repo)])

        assert result.exit_code == 0
        # Should contain numeric counts
        assert any(char.isdigit() for char in result.output)

    def test_status_mentions_claude_md(self, fake_repo):
        """Status output mentions whether CLAUDE.md exists."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])
        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        result = runner.invoke(app, ["status", "--path", str(fake_repo)])

        assert "CLAUDE.md" in result.output

    def test_status_before_scan_shows_not_generated(self, fake_repo):
        """Status before scanning tells user to run scan."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        result = runner.invoke(app, ["status", "--path", str(fake_repo)])

        assert result.exit_code == 0
        output_lower = result.output.lower()
        assert "not yet" in output_lower or "scan" in output_lower


# ─────────────────────────────────────────────────────────────────────────────
# memex query
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryCommand:

    def test_query_requires_init(self, tmp_path):
        """memex query exits with error if not initialized."""
        result = runner.invoke(app, ["query", "auth", "--path", str(tmp_path)])
        assert result.exit_code != 0

    def test_query_on_empty_store_shows_helpful_message(self, fake_repo):
        """Querying an empty store suggests running memex scan."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])

        result = runner.invoke(app, ["query", "authentication", "--path", str(fake_repo)])

        assert result.exit_code == 0
        output_lower = result.output.lower()
        assert "no results" in output_lower or "scan" in output_lower

    def test_query_returns_results_after_scan(self, fake_repo):
        """After scanning, query returns matching records."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])
        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        # The fake_repo has a "Use JWT for stateless auth" decision
        result = runner.invoke(app, [
            "query", "JWT authentication",
            "--path", str(fake_repo)
        ])

        assert result.exit_code == 0
        # Should show some results
        assert "JWT" in result.output or "decision" in result.output.lower()

    def test_query_top_k_limits_results(self, fake_repo):
        """--top flag limits the number of results shown."""
        runner.invoke(app, ["init", "--path", str(fake_repo)])
        runner.invoke(app, ["scan", "--path", str(fake_repo), "--no-llm"])

        result = runner.invoke(app, [
            "query", "anything",
            "--path", str(fake_repo),
            "--top", "1"
        ])

        assert result.exit_code == 0
        # Count numbered results in output (1., 2., etc.)
        import re
        numbered = re.findall(r"^\d+\.", result.output, re.MULTILINE)
        assert len(numbered) <= 1