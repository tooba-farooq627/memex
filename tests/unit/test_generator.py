"""
tests/unit/test_generator.py
===============================
Tests for CLAUDE.md and AGENTS.md generation.

These tests use the `populated_store` fixture which has one Decision,
one Bug (high-risk), and one Component pre-loaded.

SNAPSHOT TESTING APPROACH:
    Rather than asserting exact CLAUDE.md content (which is brittle),
    we assert structural properties:
        - Required sections are present
        - High-risk bugs appear before low-risk ones
        - Content stays within token limits
        - All records are represented
"""

import pytest
from pathlib import Path

from memex.generator.claude_md import ClaudeMdGenerator
from memex.generator.agents_md import AgentsMdGenerator


class TestClaudeMdGenerator:

    def test_generates_non_empty_content(self, populated_store, sample_config, tmp_path):
        """generate() returns non-empty string."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)
        assert len(content) > 100

    def test_contains_project_name(self, populated_store, sample_config, tmp_path):
        """CLAUDE.md includes the project name (from folder name)."""
        project_dir = tmp_path / "my_cool_project"
        project_dir.mkdir()

        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=project_dir)

        assert "my_cool_project" in content

    def test_contains_decision_title(self, populated_store, sample_config, tmp_path):
        """The decision record's title appears in the output."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # sample_decision title: "Use Redis for session storage"
        assert "Redis" in content

    def test_contains_bug_title(self, populated_store, sample_config, tmp_path):
        """The bug record's title appears in the output."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # sample_bug title: "Race condition in checkout flow"
        assert "Race condition" in content

    def test_contains_component_name(self, populated_store, sample_config, tmp_path):
        """The component record's name appears in the output."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # sample_component name: "PaymentService"
        assert "PaymentService" in content

    def test_high_risk_bugs_appear_before_decisions(
        self, populated_store, sample_config, tmp_path
    ):
        """
        High-risk bugs should appear before decisions in CLAUDE.md because
        they're the most critical context (prevents regression).
        """
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        bug_pos = content.find("Race condition")
        decision_pos = content.find("Redis")

        # Both should be present
        assert bug_pos != -1
        assert decision_pos != -1
        # Bug warning section should appear before architectural decisions
        assert bug_pos < decision_pos

    def test_respects_token_limit(self, populated_store, sample_config, tmp_path):
        """
        Generated content stays within max_context_tokens * 4 chars.
        (sample_config uses max_context_tokens=1000, so max ~4000 chars)
        """
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        max_chars = sample_config.output.max_context_tokens * 4
        assert len(content) <= max_chars + 200  # Allow small overshoot for trim marker

    def test_empty_store_generates_gracefully(self, tmp_store, sample_config, tmp_path):
        """
        Generating CLAUDE.md with an empty store doesn't raise.
        Returns a valid (minimal) markdown string.
        """
        gen = ClaudeMdGenerator(store=tmp_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # Should still have at least the header
        assert isinstance(content, str)
        assert len(content) > 0

    def test_contains_memex_attribution(self, populated_store, sample_config, tmp_path):
        """Generated file contains memex attribution so users know where it came from."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        assert "memex" in content.lower()

    def test_rationale_included_for_decisions(
        self, populated_store, sample_config, tmp_path
    ):
        """Decision rationale is included in the output."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # sample_decision rationale: "Postgres was too slow for sub-10ms reads"
        assert "Postgres" in content or "sub-10ms" in content

    def test_risk_badge_for_high_risk_bug(
        self, populated_store, sample_config, tmp_path
    ):
        """High-risk bugs show a risk indicator in the output."""
        gen = ClaudeMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        # The high-risk badge
        assert "HIGH" in content


class TestAgentsMdGenerator:

    def test_generates_non_empty_content(self, populated_store, sample_config, tmp_path):
        """generate() returns non-empty string."""
        gen = AgentsMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)
        assert len(content) > 50

    def test_contains_never_rule_for_high_risk_bug(
        self, populated_store, sample_config, tmp_path
    ):
        """High-risk bugs appear as NEVER rules in AGENTS.md."""
        gen = AgentsMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        assert "NEVER" in content

    def test_contains_always_rule_for_decision(
        self, populated_store, sample_config, tmp_path
    ):
        """Decisions appear as ALWAYS rules in AGENTS.md."""
        gen = AgentsMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        assert "ALWAYS" in content

    def test_contains_component_map(
        self, populated_store, sample_config, tmp_path
    ):
        """Component map section is present."""
        gen = AgentsMdGenerator(store=populated_store, config=sample_config)
        content = gen.generate(project_root=tmp_path)

        assert "PaymentService" in content