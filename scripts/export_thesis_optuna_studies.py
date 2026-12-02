"""One-off export of the thesis' Optuna studies (2022 pickles) to CSV and JSON.

The four studies were pickled with joblib and Optuna 3.0 in 2022 and cannot be unpickled with
current Optuna releases, so this script runs in a throwaway environment with the old versions:

    uv run --no-project --python 3.10 --with "optuna==3.0.3" --with "pandas<2" --with joblib \
        python scripts/export_thesis_optuna_studies.py --archive "<thesis archive folder>"

``<thesis archive folder>`` is the original "04_MA Codes | Time Series Analysis" directory. The
results are written to ``reports/thesis_2022/<model>/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

STUDIES = {
    "sarima_univariate": "01_Univariate Time Series Analysis/01_SARIMA/02_SARIMA_Optuna_HPO_results/"
    "01_SARIMA_Optuna_HPO_6MonthsForecast_ParamsMax4_V1.pkl",
    "deepar_univariate": "01_Univariate Time Series Analysis/02_DeepAR/02_DeepAR_Optuna_HPO_results/"
    "01_DeepAR_Optuna_HPO_6MonthsForecast_With_Seed_V1.pkl",
    "sarimax_multivariate": "02_Multivariate Time Series Analysis/01_SARIMAX/02_SARIMAX_Optuna_HPO_results/"
    "01_SARIMAX_Optuna_HPO_6MonthsForecast_ParamsMax4_V2.pkl",
    "deepar_multivariate": "02_Multivariate Time Series Analysis/02_DeepAR/02_DeepAR_Optuna_HPO_results/"
    "01_DeepAR_Optuna_HPO_6MonthsForecast_V1.pkl",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, required=True, help="original thesis code folder")
    parser.add_argument("--out", type=Path, default=Path("reports/thesis_2022"))
    args = parser.parse_args()

    for model, relative_path in STUDIES.items():
        study = joblib.load(args.archive / relative_path)
        out_dir = args.out / model
        out_dir.mkdir(parents=True, exist_ok=True)

        trials = study.trials_dataframe(
            attrs=(
                "number",
                "value",
                "datetime_start",
                "datetime_complete",
                "duration",
                "params",
                "state",
            )
        )
        trials.to_csv(out_dir / "optuna_trials.csv", index=False)

        completed = [t for t in study.trials if t.value is not None]
        summary = {
            "study_name": study.study_name,
            "direction": study.direction.name.lower(),
            "n_trials": len(study.trials),
            "n_completed_trials": len(completed),
            "best_trial": study.best_trial.number,
            "best_value": study.best_value,
            "best_params": study.best_params,
            "source_file": Path(relative_path).name,
        }
        (out_dir / "optuna_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{model}: {summary['n_trials']} trials, best value {summary['best_value']:.4f}")


if __name__ == "__main__":
    main()
