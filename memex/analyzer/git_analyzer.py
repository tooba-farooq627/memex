"""
memex/analyzer/git_analyzer.py — Git History Analyzer
=======================================================
Reads the project's git history to automatically detect:

    1. Bug fix commits
       Commit messages matching patterns like:
       - "fix: ..."
       - "hotfix: ..."
       - "closes #42" / "fixes #42" / "resolves #42"
       These are converted to Bug records with the commit SHA as source.

    2. High-churn files
       Files with the most commits in the last 90 days are flagged
       as high-risk. If a file changes 40+ times in 3 months, it's
       an area worth paying extra attention to in code review.

WHY GITPYTHON (not subprocess):
    - Provides a proper Python object model for commits, diffs, blame
    - No shell injection risk (no string interpolation into git commands)
    - Works on Windows without Git in PATH (uses libgit2 under the hood)
    - Easier to mock in tests

NO LLM CALLS:
    This entire module runs without any API calls. Pure git data.
    This means it works even in --no-llm mode and with no API key.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import NamedTuple

from git import Repo, InvalidGitRepositoryError    # GitPython
from git.exc import GitCommandError

from memex.config import MemexConfig
from memex.memory.models import Bug, Component


# ─────────────────────────────────────────────────────────────────────────────
# Commit message patterns that indicate a bug fix
# ─────────────────────────────────────────────────────────────────────────────

# Conventional commits fix prefix: "fix: something" or "fix(scope): something"
_FIX_PREFIX_RE = re.compile(r"^(fix|hotfix|bugfix|patch)(\([^)]+\))?:", re.IGNORECASE)

# GitHub/GitLab/Jira issue closers in commit message body
_ISSUE_CLOSER_RE = re.compile(
    r"\b(closes?|fixes?|resolves?)\s+#(\d+)",
    re.IGNORECASE
)

# How many days of history to consider for churn analysis
_CHURN_WINDOW_DAYS = 90


class ChurnRecord(NamedTuple):
    """Represents a file's commit frequency — used for high-churn detection."""
    file_path: str
    commit_count: int


class GitAnalyzer:
    """
    Analyzes a git repository to extract bug patterns and churn data.

    Usage:
        analyzer = GitAnalyzer(repo_path=Path("."), config=config)
        bugs = analyzer.extract_bug_fixes()
        hot_files = analyzer.get_high_churn_files()
    """

    def __init__(self, repo_path: Path, config: MemexConfig):
        self.repo_path = repo_path
        self.config = config

        # Open the git repository — raises InvalidGitRepositoryError
        # if there's no .git directory here
        try:
            self.repo = Repo(str(repo_path), search_parent_directories=True)
        except InvalidGitRepositoryError:
            # Not a git repo — this is fine, we just won't have git data
            self.repo = None

    def is_git_repo(self) -> bool:
        """Returns True if this project is a git repository."""
        return self.repo is not None

    def get_recent_commits(self, limit: int | None = None) -> list:
        """
        Return recent commits from HEAD, up to config.scan.git_history_depth.

        Args:
            limit: Override the depth limit (used in tests).

        Returns:
            List of gitpython Commit objects, newest first.
        """
        if not self.is_git_repo():
            return []

        depth = limit or self.config.scan.git_history_depth

        try:
            # repo.iter_commits() walks the commit graph from HEAD
            return list(self.repo.iter_commits(max_count=depth))
        except GitCommandError:
            # Can happen on repos with no commits yet
            return []

    def extract_bug_fixes(self) -> list[Bug]:
        """
        Scan commit history for bug fix commits and return Bug records.

        Heuristic: a commit is a "bug fix" if its message matches one of:
            - fix: / hotfix: / bugfix: (conventional commits prefix)
            - "closes #N" / "fixes #N" / "resolves #N" in the message body

        Each matched commit becomes one Bug record in the memory store.
        Future AI context will warn "this file had N bugs fixed in the
        last 6 months" — a strong signal to be careful there.

        Returns:
            List of Bug records derived from commit messages.
        """
        if not self.is_git_repo():
            return []

        bugs = []
        commits = self.get_recent_commits()

        for commit in commits:
            message = commit.message.strip()
            first_line = message.splitlines()[0] if message else ""

            # Check if this commit looks like a bug fix
            is_fix = bool(_FIX_PREFIX_RE.match(first_line))
            issue_matches = _ISSUE_CLOSER_RE.findall(message)

            if not is_fix and not issue_matches:
                continue

            # Get the files changed in this commit
            try:
                changed_files = list(commit.stats.files.keys())
            except Exception:
                changed_files = []

            # Build a title from the commit message's first line.
            # Strip the "fix: " prefix for cleaner display.
            title = _FIX_PREFIX_RE.sub("", first_line).strip() or first_line
            if not title:
                continue

            # Get issue references if present
            commit_ref = issue_matches[0][1] if issue_matches else None

            # Deterministic ID from commit SHA + title
            record_id = hashlib.sha256(
                f"{commit.hexsha}:{title}".encode()
            ).hexdigest()[:16]

            # Convert git commit timestamp to timezone-aware datetime
            commit_dt = datetime.fromtimestamp(
                commit.committed_date,
                tz=timezone.utc
            )

            bug = Bug(
                id=record_id,
                title=title,
                root_cause="",           # Not available from commit message alone
                fix_summary=message,     # Full commit message as the fix summary
                files_affected=changed_files[:10],  # Cap at 10 files per bug
                commit_fixed=commit.hexsha[:8],      # Short SHA for readability
                recurrence_risk=_estimate_risk(changed_files),
                created_at=commit_dt,
            )
            bugs.append(bug)

        return bugs

    def get_high_churn_files(self, top_n: int = 10) -> list[ChurnRecord]:
        """
        Find the files with the most commits in the last CHURN_WINDOW_DAYS days.

        High-churn files are important to highlight in CLAUDE.md because:
        - They change frequently = more likely to have subtle bugs
        - AI should be extra careful when suggesting changes there
        - Reviewers should pay more attention to PRs touching these files

        Args:
            top_n: How many high-churn files to return.

        Returns:
            List of ChurnRecord namedtuples, sorted by commit_count descending.
        """
        if not self.is_git_repo():
            return []

        # Calculate the cutoff date for the churn window
        cutoff = datetime.now(timezone.utc) - timedelta(days=_CHURN_WINDOW_DAYS)

        # Count how many commits each file appears in within the window
        file_commit_count: Counter = Counter()

        try:
            for commit in self.repo.iter_commits(max_count=self.config.scan.git_history_depth):
                # Convert commit timestamp and check if it's within the window
                commit_dt = datetime.fromtimestamp(commit.committed_date, tz=timezone.utc)
                if commit_dt < cutoff:
                    break  # Commits are ordered newest-first, so we can stop here

                for file_path in commit.stats.files:
                    file_commit_count[file_path] += 1

        except GitCommandError:
            return []

        # Return the top N most changed files
        return [
            ChurnRecord(file_path=fp, commit_count=count)
            for fp, count in file_commit_count.most_common(top_n)
        ]

    def get_change_frequency(self, file_path: str, days: int = 90) -> int:
        """
        Return how many commits touched a specific file in the last N days.

        Used in tests to verify churn counting logic.

        Args:
            file_path: Relative path to the file.
            days: How far back to look.

        Returns:
            Integer commit count.
        """
        if not self.is_git_repo():
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        count = 0

        try:
            for commit in self.repo.iter_commits(paths=file_path, max_count=500):
                commit_dt = datetime.fromtimestamp(commit.committed_date, tz=timezone.utc)
                if commit_dt < cutoff:
                    break
                count += 1
        except GitCommandError:
            pass

        return count


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _estimate_risk(changed_files: list[str]) -> str:
    """
    Estimate bug recurrence risk based on which files were changed.

    Heuristic:
        - Core auth, payment, or checkout files → high risk
        - Test files only → low risk
        - Everything else → medium risk

    This is a rough heuristic. Users can override with @memex: bug: annotations.
    """
    if not changed_files:
        return "medium"

    # High-risk file patterns — these areas are sensitive
    high_risk_patterns = [
        "auth", "payment", "checkout", "billing",
        "security", "permission", "credential", "token",
        "migration", "database", "schema",
    ]

    # If all changed files are tests, the risk of the bug recurring is lower
    all_tests = all("test" in f.lower() or "spec" in f.lower() for f in changed_files)
    if all_tests:
        return "low"

    # Check for high-risk keywords in file paths
    for f in changed_files:
        if any(kw in f.lower() for kw in high_risk_patterns):
            return "high"

    return "medium"