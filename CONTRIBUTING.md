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

Every module, class and function has a
[Google-style docstring](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings).
That includes private helpers and tests. A docstring contains:

- a one-line summary, followed by a short explanation of the **logic**: the steps the code
  takes and why;
- `Args:`, `Returns:` (or `Yields:`) and `Raises:` sections where they apply;
- an `Example:` section for small, pure helpers. Examples are run as tests by
  `tests/test_docstring_examples.py`, so they must stay correct.

Inside function bodies, add a one-line comment every few lines that explains the next step:
*what* happens and *why*, not the Python syntax.

```python
def split_last(data: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Split off the last ``horizon`` observations as the test set.

    Args:
        data: Time-ordered series.
        horizon: Number of observations in the test set.

    Returns:
        The training part and the test part, in this order.

    Raises:
        ValueError: If ``horizon`` leaves no observation in one of the parts.

    Example:
        >>> train, test = split_last(pd.Series(range(10)), horizon=3)
        >>> test.tolist()
        [7, 8, 9]
    """
    # Both parts must contain at least one observation.
    if not 0 < horizon < len(data):
        raise ValueError(f"horizon must be between 1 and {len(data) - 1}, got {horizon}.")
    return data.iloc[:-horizon], data.iloc[-horizon:]
```

ruff enforces the docstring rules: pydocstyle (`D`, Google convention) plus pydoclint's checks for
documented return values and raised exceptions (`DOC201`, `DOC402`, `DOC501`). Missing or
incomplete docstrings therefore fail `uv run ruff check .`, the git hooks and CI. Typer
commands pass their `--help` text with `help=...`, so their docstrings can have `Args:` sections
without changing the CLI help.

## Upgrading uv

CI pins the uv version that wrote `uv.lock` (`UV_VERSION` in `.github/workflows/ci.yml`). After
upgrading uv locally, do these in the same commit:

1. Run `uv lock`.
2. Bump `UV_VERSION`.
3. Bump the `uv_build` requirement in `pyproject.toml`, if needed.
