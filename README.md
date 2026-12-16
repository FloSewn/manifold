# manifold

## Development Setup (GitHub Codespaces)

Since Codespaces are deleted after each session to save compute and storage quotas, set up the local environment once whenever you spin up a new container:

### 1. Install Dependencies & Virtual Environment
Creates the `.venv` directory and installs all project and development dependencies (`ruff`, `mypy`, `pre-commit`, `pytest`):
```bash
UV_HTTP_TIMEOUT=120 uv sync --dev
```

### 2. Enable git hooks
```bash
uv run pre-commit install
uv run pre-commit install --hook-type commit-msg
```


### 3. Check with ruff
```bash
uv run ruff format .
uv run ruff check --fix .
```