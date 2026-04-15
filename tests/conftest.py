"""
tests/conftest.py — Shared Pytest Fixtures
============================================
This file is automatically loaded by pytest before any test runs.
Fixtures defined here are available to ALL test files without importing.

WHAT'S IN HERE:
    fake_repo       → Creates a real temporary git repo with known commits.
                      Used by git_analyzer tests and integration tests.

    tmp_store       → A fresh MemoryStore backed by a temp directory.
                      Used by store tests and generator tests.

    sample_config   → A MemexConfig with fast/local settings for testing.
                      Uses local embeddings, short git history depth.

    populated_store → A store pre-loaded with one of each record type.
                      Used by generator tests.

WHY REAL GIT (not mocked):
    We use a real temporary git repo instead of mocking GitPython because:
    - Git behavior is complex and mocks often miss edge cases
    - A real repo is cheap to create (sub-second) and guaranteed correct
    - Tests that pass against real git are more trustworthy
    The fake_repo fixture creates a known commit history we can assert against.

WHY TMP_PATH (pytest built-in):
    pytest's `tmp_path` fixture gives each test a unique temp directory
    that is automatically cleaned up after the test run. We build on top
    of it rather than using tempfile.mkdtemp() manually.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from memex.config import MemexConfig, EmbeddingsConfig, ScanConfig, OutputConfig
from memex.memory.store import MemoryStore
from memex.memory.models import Decision, Bug, Component


# ─────────────────────────────────────────────────────────────────────────────
# Config fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_config() -> MemexConfig:
    """
    A MemexConfig suitable for tests.

    Key differences from production defaults:
    - git_history_depth=20: Don't read thousands of commits in tests
    - backend="local": Never make API calls to OpenAI in tests
    - max_context_tokens=1000: Keep generated files small in tests
    """
    return MemexConfig(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        embeddings=EmbeddingsConfig(backend="local"),
        scan=ScanConfig(git_history_depth=20, min_file_size=0),
        output=OutputConfig(max_context_tokens=1000),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Git repo fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    """
    Create a real temporary git repository with a known commit history.

    Commit history (oldest → newest):
        1. feat: add auth module
           - Creates auth.py with a @memex: decision: annotation
        2. fix: token expiry closes #42
           - Modifies auth.py with a @memex: bug: annotation
        3. feat: add payment service
           - Creates payments.py with a @memex: decision: annotation

    Returns:
        Path to the temporary git repository root.
    """
    repo = tmp_path / "project"
    repo.mkdir()

    # Initialize git repo and set identity (required for commits)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@memex.dev")
    _git(repo, "config", "user.name", "Memex Tester")

    # ── Commit 1: auth module ─────────────────────────────────────────────
    auth_py = repo / "auth.py"
    auth_py.write_text(
        '"""\nAuth module.\n"""\n'
        "# @memex: decision: Use JWT for stateless auth\n"
        "# rationale: Scales horizontally without shared session state\n"
        "# alternatives: Server-side sessions (rejected: requires sticky sessions)\n"
        "\n"
        "def login(username: str, password: str) -> str:\n"
        "    \"\"\"Return a JWT token on successful login.\"\"\"\n"
        "    pass\n"
        "\n"
        "def verify_token(token: str) -> dict:\n"
        "    \"\"\"Verify a JWT token and return its payload.\"\"\"\n"
        "    pass\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: add auth module")

    # ── Commit 2: bug fix ─────────────────────────────────────────────────
    auth_py.write_text(
        '"""\nAuth module.\n"""\n'
        "# @memex: decision: Use JWT for stateless auth\n"
        "# rationale: Scales horizontally without shared session state\n"
        "# alternatives: Server-side sessions (rejected: requires sticky sessions)\n"
        "\n"
        "# @memex: bug: JWT tokens not expiring\n"
        "# root_cause: exp claim was not being validated in verify_token\n"
        "# fix: Added explicit exp check before returning payload\n"
        "# risk: high\n"
        "\n"
        "import time\n"
        "\n"
        "def login(username: str, password: str) -> str:\n"
        "    pass\n"
        "\n"
        "def verify_token(token: str) -> dict:\n"
        "    \"\"\"Verify JWT and check expiry.\"\"\"\n"
        "    pass\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fix: JWT tokens not expiring closes #42")

    # ── Commit 3: payment service ─────────────────────────────────────────
    payments_py = repo / "payments.py"
    payments_py.write_text(
        '"""\nPayment processing.\n"""\n'
        "# @memex: decision: Use Stripe as payment processor\n"
        "# rationale: Best SDK quality, handles SCA compliance automatically\n"
        "# alternatives: PayPal (rejected: poor DX), Braintree (rejected: complex setup)\n"
        "\n"
        "def charge(amount: int, currency: str, customer_id: str) -> dict:\n"
        "    \"\"\"Charge a customer via Stripe.\"\"\"\n"
        "    pass\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: add payment service")

    return repo


def _git(repo: Path, *args: str) -> None:
    """
    Run a git command in the given repo directory.

    Raises subprocess.CalledProcessError if the command fails.
    The check=True parameter ensures failures don't silently pass.
    """
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,    # Don't pollute test output with git messages
    )


# ─────────────────────────────────────────────────────────────────────────────
# Store fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_store(tmp_path: Path, sample_config: MemexConfig) -> MemoryStore:
    """
    A fresh, empty MemoryStore backed by a temporary directory.

    Used by tests that need a clean store to add records to.
    Automatically cleaned up after the test.
    """
    db_path = tmp_path / ".memex"
    db_path.mkdir()
    return MemoryStore(db_path=db_path, config=sample_config)


@pytest.fixture
def sample_decision() -> Decision:
    """A valid Decision record for use in tests."""
    return Decision(
        id="decision_abc123",
        title="Use Redis for session storage",
        rationale="Postgres was too slow for sub-10ms reads",
        alternatives=["JWT (can't invalidate)", "Memcached (no persistence)"],
        files=["src/auth/session.py"],
        commit="abc1234",
        created_at=datetime(2025, 11, 3, 10, 0, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def sample_bug() -> Bug:
    """A valid Bug record for use in tests."""
    return Bug(
        id="bug_xyz789",
        title="Race condition in checkout flow",
        root_cause="Two concurrent requests both read stock=1, both decremented to 0",
        fix_summary="Added SELECT FOR UPDATE in checkout transaction",
        files_affected=["src/checkout/service.py", "src/inventory/models.py"],
        commit_fixed="def5678",
        recurrence_risk="high",
        created_at=datetime(2025, 10, 15, 14, 30, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def sample_component() -> Component:
    """A valid Component record for use in tests."""
    return Component(
        id="comp_lmn456",
        name="PaymentService",
        kind="class",
        file_path="src/payments/service.py",
        description="Handles Stripe and PayFast integration. Uses idempotency keys on all charge attempts.",
        dependencies=["stripe", "StripeClient", "PaymentRecord"],
        last_modified=datetime(2025, 12, 1, 9, 0, 0, tzinfo=timezone.utc),
        change_frequency=12,
    )


@pytest.fixture
def populated_store(
    tmp_store: MemoryStore,
    sample_decision: Decision,
    sample_bug: Bug,
    sample_component: Component,
) -> MemoryStore:
    """
    A MemoryStore pre-populated with one Decision, one Bug, and one Component.

    Used by generator tests that need data to render.
    """
    tmp_store.add(sample_decision)
    tmp_store.add(sample_bug)
    tmp_store.add(sample_component)
    return tmp_store