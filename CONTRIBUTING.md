# Contributing to VideoKB

Thank you for helping improve VideoKB!

## Development Setup

Requirements:
- Python `>=3.11,<3.14` (Python 3.12 recommended)
- [`uv`](https://docs.astral.sh/uv/) package manager
- Optional: Node.js 20+ (for frontend template compilation and pure-JS unit checks)

### Windows (PowerShell)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev,mcp]"
```

### Linux / macOS

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,mcp]"
```

## Verification Checks

Run all lint and unit tests before opening a pull request:

```bash
# Lint
ruff check videokb tests eval

# Full test suite (all tests run in isolated tmp_path without touching data/ or inbox/)
pytest -v
```

If you modify `videokb/static/` or `docs/index.html`, verify that `pytest -v` runs the Node `Vue.compile()` checks without errors or warnings.

## Coding & Review Guidelines

1. **Test Isolation**: Never read or mutate `data/` or `inbox/` in tests. Use `tmp_path` and existing fixtures in `tests/conftest.py`.
2. **Frontend Security & Style**:
   - No-build Vue 3 ESM (`videokb/static/` & `docs/index.html`): **never** use `v-html` or `innerHTML`.
   - Every `<button>` must include an `active:` press state.
   - Avoid em-dashes (`—`) in UI copy.
3. **Privacy & Hygiene**:
   - Never commit `.env`, `data/`, `inbox/`, API keys, cookies, or personal absolute paths.
   - Avoid overly broad `pytest.raises(Exception)` assertions; assert concrete exception types.
4. **PowerShell 5.1 Compatibility**: Windows scripts (`install.ps1`, `.bat`, docs snippets) must remain PowerShell 5.1 compatible (no `&&` / `||` chaining).

## Pull Request Process

1. Fork the repository and create a topic branch from `master`.
2. Keep changes focused and add/update tests in `tests/`.
3. Ensure `ruff check videokb tests eval` and `pytest -v` pass cleanly.
4. Submit a clear pull request describing the motivation, changes, and verification steps.
