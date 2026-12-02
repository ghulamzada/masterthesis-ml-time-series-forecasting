# Contributing

## Setup

1. Install [uv](https://docs.astral.sh/uv/) (version 0.11.28 or newer).
2. Create the environment and install the git hooks:

   ```bash
   uv sync                          # project + dev tools (pytest, ruff, mypy, pre-commit)
   uv run pre-commit install        # git hooks: checks on commit, checks + tests on push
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
| Commit checks on all files | `uv run pre-commit run --all-files` |
| Push checks on all files (incl. tests) | `uv run pre-commit run --all-files --hook-stage pre-push` |
| Add a dependency | `uv add <package>` (with `--dev`, `--group notebooks` or `--optional <extra>`) |

## Git hooks

`uv run pre-commit install` installs two git hooks, configured in
[`.pre-commit-config.yaml`](.pre-commit-config.yaml):

| Hook | Runs on | Checks |
|---|---|---|
| `pre-commit` | the staged files of every `git commit` | file hygiene (large files, merge conflicts, YAML/TOML syntax, private keys, line endings, trailing whitespace), ruff lint, ruff format check, mypy, `uv lock --check`, nbstripout, gitleaks |
| `pre-push` | the files changed by the commits of every `git push` | ruff lint, ruff format check, mypy and the test suite, as a safety net before CI |

- **Same versions as CI.** ruff, mypy and pytest run through `uv run`, so they use the versions
  pinned in `uv.lock`, just like CI.
- **Check-only.** The ruff, mypy and test hooks never change your files. If ruff fails, run
  `uv run ruff check --fix . && uv run ruff format .`, review the changes, stage them and commit
  again. Only the file-hygiene hooks and nbstripout fix files themselves; stage their changes and
  commit again.
- **Fast.** With warm caches, the commit checks take about 4 seconds and the push checks about
  3 seconds, even on all files. The push checks skip the opt-in `slow` and `online` tests.
- **Bypass only in emergencies.** `git commit --no-verify` and `git push --no-verify` skip the
  hooks, but CI runs the same checks on every pull request.

## Conventions

- Library code lives in `src/bev_ml_forecast/`. Tests mirror that structure under `tests/`.
- File and module names say what the file contains: `germany_bev_share.py`, not `germany.py`;
  `kba_registrations.py`, not `kba.py`. Avoid generic names (`utils`, `helpers`, `base`, `misc`)
  and names that shadow the standard library (`logging.py`).
- Thesis artefacts are frozen: never change the code, outputs or data of the original notebooks,
  datasets and result files in `notebooks/archive/`, `data/raw/thesis/` and `reports/thesis_2022/`.
  Clearer file names, wording fixes in notebook markdown and the documentation next to them
  (`README.md`, `metrics.json`) are fine. The exact originals stay under the git tag `thesis-2022`.
- Never commit credentials. gitleaks runs as a pre-commit hook and in CI.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `build:`, `ci:`, `chore:`, …).

## Docstrings and comments

- Public modules, classes and functions get a
  [Google-style docstring](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings):
  a one-line summary plus `Args:`, `Returns:` (or `Yields:`) and `Raises:` where they apply.
- Private helpers and tests need only a one-line summary.
- Small, pure helpers get an `Example:` section. Examples run as tests, so they must stay correct.
- Comments explain *why* (e.g. a thesis choice or a leakage rule), not *what* the code does.

ruff checks these rules on every commit and in CI.

## Upgrading uv

CI pins the uv version that wrote `uv.lock` (`UV_VERSION` in `.github/workflows/ci.yml`). After
upgrading uv locally, do these in the same commit:

1. Run `uv lock`.
2. Bump `UV_VERSION`.
3. Bump the `uv_build` requirement in `pyproject.toml`, if needed.
