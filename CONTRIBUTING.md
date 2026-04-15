# Contributing to memex

Thanks for wanting to contribute. Here's how the project works and what's expected.

## Setup

```bash
git clone https://github.com/tooba-farooq627/memex
cd memex-cli
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running tests

```bash
pytest                              # All tests
pytest tests/unit/                  # Fast unit tests only
pytest tests/integration/           # Integration tests (slower, ~10s)
pytest --cov=memex                  # With coverage report
pytest -k "test_annotation"         # Filter by test name
```

All PRs must pass `pytest` and `ruff check memex/ tests/` with no errors.

## Code style

- **Formatter**: `ruff format memex/ tests/`
- **Linter**: `ruff check memex/ tests/`
- **Line length**: 100 characters
- **Comments**: Every non-trivial function needs a docstring explaining WHY, not just WHAT

## Adding a new annotation type

1. Add the new type to `_ANNOTATION_RE` in `analyzer/annotation_parser.py`
2. Add a new model in `memory/models.py` (or extend an existing one)
3. Add to `generator/claude_md.py` so it renders in the output
4. Write unit tests in `tests/unit/test_annotation_parser.py`

## Adding a new LLM provider

1. Add the provider name to `Literal[...]` in `config.py`
2. Handle the model string prefix in `llm/client.py:_build_model_string()`
3. Add the API key env var to `watcher.py:_has_api_key()`
4. Document it in `README.md` and `memex.toml.example`

## PR checklist

- [ ] Tests pass: `pytest`
- [ ] Linter passes: `ruff check memex/ tests/`
- [ ] New code has docstrings
- [ ] README updated if adding a new feature or command