# Configurations

| Folder / file | Content |
|---|---|
| [`thesis_reproduction/`](thesis_reproduction/) | The four thesis experiments (SARIMA, SARIMAX, DeepAR univariate and multivariate) with the thesis' data and settings; `bev-ml-forecast reproduce` runs them |
| [`experiments_2017_to_today/`](experiments_2017_to_today/) | New experiments on Germany's KBA series from 2017 to today, evaluated with rolling backtests |
| [`what_if_scenarios/`](what_if_scenarios/) | Hypothetical policy events for `bev-ml-forecast forecast --scenario` |
| [`subsidy_policy_events.yaml`](subsidy_policy_events.yaml) | History of German EV purchase subsidies (dates verified against official sources), used by models with `policy_events: true` |
| [`subsidy_amounts.yaml`](subsidy_amounts.yaml) | Federal BEV subsidy in EUR thousand per car over time, used by models with `subsidy_amounts: true` |

## Experiment files

Run with `uv run bev-ml-forecast backtest|tune|forecast <file>`. The file is validated when it is
loaded (`src/bev_ml_forecast/experiment_config.py`), so typos and impossible combinations fail
immediately with a clear message.

```yaml
name: my_experiment            # results go to results/my_experiment/
dataset: germany               # thesis_univariate | thesis_multivariate | germany
evaluation:
  method: rolling              # holdout (last `horizon` months) | rolling
  horizon: 6
  test_months: 24              # rolling: forecasts into the last 24 months
models:
  - name: sarima_policy        # any unique name
    type: sarima               # naive, seasonal_naive, drift, auto_arima, auto_ets, auto_theta,
                               # sarima, deepar, chronos, bass_diffusion, ensemble
    params: {order: [3, 2, 1], seasonal_order: [1, 0, 0, 12]}
    policy_events: true        # sarima and auto_arima only
    # subsidy_amounts: true             # sarima and auto_arima: subsidy in EUR thousand
    # exogenous: other_countries        # thesis_multivariate only (SARIMAX / global DeepAR)
    # future_exogenous: actual          # SARIMAX: actual (evaluation) | seasonal_heuristic
    # seeds: [1, 2, 3, 4, 5]            # stochastic models: results averaged over the seeds
  - name: combined
    type: ensemble             # combines other models of the same file
    params: {members: [sarima_policy, drift], combination: median}
tuning:                        # optional, for `tune`
  model: sarima_policy
  method: grid                 # grid | optuna | auto_arima
  search_space: small_sarima   # thesis_sarima | small_sarima | thesis_deepar | deepar
  selection: validation        # validation (recommended) | test (thesis procedure)
```

## Scenario files

Same format as `subsidy_policy_events.yaml`. Each event must reuse a regressor the model has learned
(e.g. `pull_forward_before_subsidy_change`) or set `assumed_effect` (percentage points).
