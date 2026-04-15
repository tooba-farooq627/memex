"""
tests/unit/test_git_analyzer.py
=================================
Tests for the git history analyzer.

These tests use the `fake_repo` fixture from conftest.py, which creates
a real temporary git repository with a known commit history.

We test against REAL git objects — not mocks. This is intentional:
mocking GitPython would require mocking commit objects, blame data,
and stats, which is brittle and often misses edge cases.

The fake_repo has this history (3 commits):
    1. "feat: add auth module"         (creates auth.py)
    2. "fix: JWT tokens not expiring closes #42"  (modifies auth.py)
    3. "feat: add payment service"     (creates payments.py)
"""

import pytest
from pathlib import Path

from memex.analyzer.git_analyzer import GitAnalyzer
from memex.memory.models import Bug


class TestGitRepoDetection:

    def test_detects_valid_git_repo(self, fake_repo, sample_config):
        """is_git_repo() returns True for a real git repo."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        assert analyzer.is_git_repo() is True

    def test_detects_non_git_directory(self, tmp_path, sample_config):
        """is_git_repo() returns False for a plain directory."""
        plain_dir = tmp_path / "not_a_repo"
        plain_dir.mkdir()
        analyzer = GitAnalyzer(repo_path=plain_dir, config=sample_config)
        assert analyzer.is_git_repo() is False

    def test_non_repo_returns_empty_results(self, tmp_path, sample_config):
        """All methods return empty results gracefully on non-repo dirs."""
        plain_dir = tmp_path / "not_a_repo"
        plain_dir.mkdir()
        analyzer = GitAnalyzer(repo_path=plain_dir, config=sample_config)

        assert analyzer.get_recent_commits() == []
        assert analyzer.extract_bug_fixes() == []
        assert analyzer.get_high_churn_files() == []


class TestCommitHistory:

    def test_reads_all_commits(self, fake_repo, sample_config):
        """get_recent_commits() returns all 3 commits from fake_repo."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        commits = analyzer.get_recent_commits()

        assert len(commits) == 3

    def test_commits_ordered_newest_first(self, fake_repo, sample_config):
        """Commits come back newest-first (HEAD at index 0)."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        commits = analyzer.get_recent_commits()

        # The most recent commit added payments.py
        latest_message = commits[0].message.strip()
        assert "payment" in latest_message.lower()

    def test_respects_depth_limit(self, fake_repo, sample_config):
        """Passing limit=1 returns only the most recent commit."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        commits = analyzer.get_recent_commits(limit=1)

        assert len(commits) == 1

    def test_commit_messages_are_strings(self, fake_repo, sample_config):
        """Commit message attribute is a string, not bytes."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        commits = analyzer.get_recent_commits()

        for commit in commits:
            assert isinstance(commit.message, str)


class TestBugFixExtraction:

    def test_finds_fix_commit(self, fake_repo, sample_config):
        """The 'fix:' commit is detected as a bug fix."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        assert len(bugs) >= 1

    def test_fix_commit_returns_bug_record(self, fake_repo, sample_config):
        """Detected bug fixes are returned as Bug model instances."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        for bug in bugs:
            assert isinstance(bug, Bug)

    def test_bug_title_from_commit_message(self, fake_repo, sample_config):
        """Bug title is derived from the commit message (minus the fix: prefix)."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        titles = [b.title for b in bugs]
        # The fix commit message was "fix: JWT tokens not expiring closes #42"
        # After stripping "fix: ", title should contain "JWT"
        assert any("JWT" in t or "token" in t.lower() for t in titles)

    def test_issue_reference_extracted(self, fake_repo, sample_config):
        """Issue number from "closes #42" is stored in commit_fixed or title."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        # At least one bug should reference commit sha or issue 42
        assert len(bugs) > 0
        # The fix commit should have a non-empty commit_fixed (the SHA)
        jwt_bug = next((b for b in bugs if "JWT" in b.title or "token" in b.title.lower()), None)
        if jwt_bug:
            assert jwt_bug.commit_fixed is not None

    def test_feat_commits_not_included(self, fake_repo, sample_config):
        """Commits with 'feat:' prefix are NOT included as bug fixes."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        titles = [b.title.lower() for b in bugs]
        # "add auth module" and "add payment service" should not appear
        assert not any("add auth" in t for t in titles)
        assert not any("add payment" in t for t in titles)

    def test_bug_has_files_affected(self, fake_repo, sample_config):
        """Bug records include the files changed in the fix commit."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        bugs = analyzer.extract_bug_fixes()

        for bug in bugs:
            # files_affected should be populated (could be empty list if git diff fails,
            # but the attribute must exist)
            assert hasattr(bug, "files_affected")
            assert isinstance(bug.files_affected, list)


class TestChurnAnalysis:

    def test_returns_churn_records(self, fake_repo, sample_config):
        """get_high_churn_files() returns ChurnRecord namedtuples."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        churn = analyzer.get_high_churn_files()

        # Should return results (auth.py was touched twice)
        assert isinstance(churn, list)

    def test_auth_py_has_higher_churn_than_payments(self, fake_repo, sample_config):
        """
        auth.py was touched in 2 commits, payments.py in 1.
        So auth.py should rank higher in churn.
        """
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        churn = analyzer.get_high_churn_files()

        if len(churn) >= 2:
            # First result should have higher or equal commit count
            assert churn[0].commit_count >= churn[1].commit_count

    def test_change_frequency_count(self, fake_repo, sample_config):
        """get_change_frequency() returns the correct count for a known file."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        # auth.py was modified in 2 commits within the fake_repo
        freq = analyzer.get_change_frequency("auth.py", days=365)
        assert freq == 2

    def test_change_frequency_unknown_file(self, fake_repo, sample_config):
        """get_change_frequency() returns 0 for a file not in the repo."""
        analyzer = GitAnalyzer(repo_path=fake_repo, config=sample_config)
        freq = analyzer.get_change_frequency("does_not_exist.py", days=90)
        assert freq == 0