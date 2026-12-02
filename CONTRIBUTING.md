# Contributing

## Setup

1. Install [uv](https://docs.astral.sh/uv/) (version 0.11.28 or newer).
2. Create the environment and install the git hooks:

   ```bash
   uv sync                          # project + dev tools (pytest, ruff, mypy, pre-commit)
   uv run pre-commit install
   ```

   Optional extras: `uv sync --extra foundation` (Chronos foundation models), `uv sync --extra viz`
   (interactive Optuna plots), and `uv sync --group notebooks` (JupyterLab).

## Everyday commands

| Task | Command |
|---|---|
| Fast tests | `uv run pytest` |
| Include slow (model training) and online (network) tests | `uv run pytest --run-slow --run-online` |
| Lint and format | `uv run ruff check --fix . && uv run ruff format .` |
| Type check | `uv run mypy` |
| All hooks on all files | `uv run pre-commit run --all-files` |
| Add a dependency | `uv add <package>` (with `--dev`, `--group notebooks` or `--optional <extra>`) |

## Conventions

- Library code lives in `src/bev_forecast/`. Tests mirror that structure under `tests/`.
- Thesis artefacts are frozen. Never modify `notebooks/archive/`, `data/raw/thesis/` or
  `reports/thesis_2022/`.
- Never commit credentials. gitleaks runs as a pre-commit hook and in CI.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `build:`, `ci:`, `chore:`, …).

## Upgrading uv

CI pins the uv version that wrote `uv.lock` (`UV_VERSION` in `.github/workflows/ci.yml`). After
upgrading uv locally, do these in the same commit:

1. Run `uv lock`.
2. Bump `UV_VERSION`.
3. Bump the `uv_build` requirement in `pyproject.toml`, if needed.
