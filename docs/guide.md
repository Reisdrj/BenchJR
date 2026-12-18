# BenchJR Usage and Extension Guide

This guide describes the execution flow implemented in the code, the contracts between components, and how to add datasets, loaders, runners, and metrics.

## 1. Overview

The main workflow is:

```text
src/benchmark/main.py
  ├─ reads config/run.yaml and config/models/<model>.yaml
  ├─ resolves a loader through DATASET_REGISTRY and loads the tables
  ├─ selects SingleRunExecutor or WindowedExecutor
  ├─ runs the model registered in MODEL_REGISTRY
  ├─ evaluates predictions and writes artifacts
  └─ saves execution_report.json beside run.yaml
```

The code separates the **algorithm** from the **execution protocol**. Algorithms live in `src/models/`; a runner in `src/runners/` adapts an algorithm to the BenchJR interface. Loaders and splitters handle data, executors orchestrate runs, and the evaluator calculates metrics from predictions.

## 2. Directory structure

| Directory/file | Responsibility |
|---|---|
| `src/benchmark/` | Program entry point, configuration loading, and registries. |
| `src/config/` | Run configuration and per-model configuration. |
| `data/` | Suggested location for local input data (absolute paths in YAML files are also supported); these files are not versioned. |
| `src/loaders/` | Dataset reading, normalization, and adaptation; `window_splitter.py` applies temporal slices. |
| `src/data/` | Data structures passed to runners, currently `RunData`. |
| `src/runners/` | Adapters that implement the `BaseRunner` contract and register with `MODEL_REGISTRY`. |
| `src/models/` | Algorithm implementations and their dependencies. Folders such as `KNN/`, `DPGNN/`, and `GLREC/` group algorithm families. |
| `src/exec/` | Single-run and windowed executors, metrics reports, and failure handling. |
| `src/evaluation/` | Evaluation interface and metric implementations. |
| `export/` | Utilities and supporting files for exporting results, such as LaTeX tables. |

Keep the adapter separate from the algorithm: the runner handles the `RunData` interface, parameters, training, and predictions; reusable algorithm-specific code belongs in `src/models/<FAMILY>/`.

## 3. Configure a run

### 3.1 Run configuration

Edit `src/config/run.yaml`. The current format uses lists of datasets and models; `main` runs the Cartesian product of those lists. Each dataset/model pair is an independent run.

Minimal example:

```yaml
datasets:
  - name: career_builder
    loader: career_builder
    sources:
      resumes_source: data/users.tsv
      jobs_source: data/jobs.tsv
      interactions_source: data/appsn.tsv
      user_history_source: data/user_history.tsv
      window_dates_source: data/window_dates.tsv

models:
  - name: userknn
```

`loader` is the registered name of the loader. `sources` is passed as keyword arguments to that loader's constructor. The `CareerBuilderDataLoader` accepts names including `resumes_source`, `jobs_source`, `interactions_source`, `user_history_source`, and `window_dates_source`. Use these argument names, not `_path` suffixes.

Relative source paths are resolved from the project root, regardless of the command's working directory. Absolute paths are also supported. The run configuration may use the legacy singular keys `dataset` and `model`, but the list format is preferred.

### 3.2 Model configuration

For each `models[].name`, `load_config()` looks for `models/<name>.yaml` (or `.json`) beside the run configuration file. Example: `src/config/models/userknn.yaml`:

```yaml
output_root: outputs/userknn
params:
  k_neighbors: 20
  n_recommendations: 20
  metric: cosine
```

The runner receives `params` as a dictionary. Each model must define `output_root`; `main` appends the dataset name to that output path. If `model_dir` is set at the root of the model YAML, it is also copied into `params`.

### 3.3 Run BenchJR

From the project root, in a Python environment with the dependencies required by the selected runners installed:

```bash
PYTHONPATH=src python -m src.benchmark.main --config config/run.yaml
```

This repository does not include `pyproject.toml` or a dependency manifest, so no dependency installation command is configured here. Relative configuration paths are resolved from `src/`, so `config/run.yaml` means `src/config/run.yaml`. To use another configuration file, place it under `src/` or provide an absolute path. The entry point imports every runner at startup, so the environment must include dependencies used by all runners, even when the run selects only one model.

## 4. Data contract

### 4.1 Normalized tables

The base loader in `src/loaders/base_loader.py` reads CSV, TSV, XLSX, and Parquet files and normalizes three DataFrames:

- **resumes/users:** key `UserID`, required column `Split`; `Description` is rebuilt from the available text columns during normalization.
- **jobs:** key `JobID`, required columns `Title` and `Description`.
- **interactions:** keys `UserID` and `JobID`, required column `Split`; `interaction_type` is optional and receives a default value.

Keys are converted to strings, surrounding whitespace is removed, and rows without valid keys are dropped. To use different source column names, pass `*_column_mapping` in `sources`. Mapping keys are source column names and values are canonical column names; for example:

```yaml
sources:
  resumes_source: data/cvs.csv
  jobs_source: data/vagas.csv
  interactions_source: data/clicks.csv
  resumes_column_mapping:
    id_candidato: UserID
    particao: Split
  jobs_column_mapping:
    id_vaga: JobID
    titulo: Title
    descricao: Description
```

The values on the right are the canonical names expected by the framework. In windowed mode, the executor separates `interactions` by `Split`: training rows go to `train_interactions`, and test rows go to `test_interactions`. The evaluator uses `test_interactions` as ground truth. Runners should learn from training interactions and must not use test ground truth to generate rankings. In single-run mode, the executor passes all interactions as training data and does not populate `test_interactions`; as a result, the central evaluator returns no metrics. To calculate metrics, provide a windowed dataset whose interactions include test labels.

In the CareerBuilder dataset described in `src/loaders/window_splitter.py`, `appsn.tsv` contains training interactions; applications from the test period are labels to predict and are not included in that table. With these files, the central executor can generate recommendations, but it cannot calculate test metrics without a separate ground-truth source.

### 4.2 `RunData`

`src/data/run_data.py` is the object passed to runner methods. Its main fields are:

- `users`, `jobs`, `train_interactions`: run data and interactions used for fitting;
- `train_users`, `test_users`: training and evaluation user populations;
- `test_interactions`: ground truth reserved for evaluation;
- `train_jobs`: training catalog; defaults to `jobs`. The current executor does not provide a separate training catalog in windowed mode.

In single-run mode, the executor passes the aggregated tables as `users`, `jobs`, and `train_interactions`; `RunData` defaults use `users` for both user populations and `jobs` for the training catalog. In windowed mode, the executor builds `RunData` for each window, splitting users and interactions by `Split`; `jobs` contains only the catalog eligible for the test period.

### 4.3 Specialized loader

`CareerBuilderDataLoader` extends `DataLoader`: it enriches resume descriptions with job history and can load `window_dates`. It does not implement temporal slicing; that responsibility belongs to `WindowSplitter`. For another dataset, create a `DataLoader` subclass and override hooks such as `_post_process_resumes()` or `_post_process_interactions()` when the canonical schema is sufficient.

## 5. Single-run and windowed execution

`build_executor()` in `src/benchmark/main.py` selects the mode based on the loader's output:

- If the loaded dictionary contains `window_dates`, it creates a `WindowSplitter` and uses `WindowedExecutor`.
- If `window_dates` is absent, it uses `SingleRunExecutor`.

`WindowSplitter` requires `WindowID` and `Split` in users; `WindowID`, `StartDate`, and `EndDate` in jobs; `WindowID` and `Split` in interactions; and `WindowID`, `train_start_date`, `train_end_date`, and `test_end_date` in `window_dates`. For CareerBuilder, it splits users by `Split`, selects interactions for each window, and restricts eligible jobs to those visible during the test period (`StartDate <= test_end_date` and `EndDate >= train_end_date`). The executor creates a new runner for each window and saves artifacts under `output_root/window_<id>/`.

Failures in a window or runner are recorded in the report and do not stop the remaining runs. Check `failures` in the JSON file to identify runs that did not produce metrics.

## 6. Add a runner

### 6.1 File, interface, and registry

Create `src/runners/my_runner.py`. Import `BaseRunner` and `MODEL_REGISTRY`, register the class under the name used in the YAML, and implement `fit()` and `predict()`:

```python
from pathlib import Path

import pandas as pd

from src.benchmark.registry import MODEL_REGISTRY
from src.data.run_data import RunData
from src.runners.base import BaseRunner


@MODEL_REGISTRY.register("my_model")
class MyRunner(BaseRunner):
    def fit(self, data: RunData, output_dir: Path) -> None:
        # Fit the algorithm using train_interactions and training data.
        ...

    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        # Return rows with UserID, JobID, and score.
        ...
```

`BaseRunner.run()` calls `prepare()`, `fit()`, and `predict()` in that order, measures each phase, and always calls `cleanup()`. `prepare()` is optional and can export or transform data; `cleanup()` can also be overridden. `fit()` should train or fit the model. `predict()` should return a DataFrame with `UserID`, `JobID`, and `score` columns; higher scores should indicate a better rank. Generate predictions for `data.test_users` over `data.jobs` (the eligible catalog), without using `data.test_interactions` to calculate scores. In single-run mode, `test_users` defaults to `users` because there is no automatic split by `Split`.

The executor saves the returned DataFrame to `recommendations.json` and passes it to the evaluator. Return `None` only when the runner intentionally handles evaluation or artifacts outside the standard flow; in that case, the central evaluator is not called.

### 6.2 Import the runner in the entry point

**In the current code, registering the class is not enough:** decorators run only when the runner module is imported. `src/benchmark/main.py` explicitly imports the available runners (`import runners.userknn_runner`, etc.) to populate `MODEL_REGISTRY` before building the executors.

When adding a runner, also add `import runners.my_runner` to the runner imports in `src/benchmark/main.py`. Then use `- name: my_model` in `run.yaml` and create `src/config/models/my_model.yaml`. Without the import, the registry will not know the class and `MODEL_REGISTRY.get()` will raise an error listing the available names.

The decorator registers a unique key when its module is imported; duplicate names raise `ValueError`. The executor retrieves the class with `MODEL_REGISTRY.get(model_name)` and creates a new instance with `params` for each run or window.

### 6.3 Parameters and artifacts

Read algorithm and runner settings from `self.params`, with suitable defaults. Use `output_dir` to persist checkpoints and run artifacts; in windowed mode, each window has its own folder. If a model requires specific preparation or exporters, call them from the runner and keep the algorithm implementation in the appropriate `src/models/` directory.

## 7. Add a loader or dataset

1. Implement the class in `src/loaders/`, accepting in `__init__` the arguments that will be listed under `sources`.
2. Make `load_all()` return a dictionary containing at least `resumes`, `jobs`, and `interactions` as DataFrames in the normalized schema. If it also returns `window_dates`, `main.py` automatically selects windowed mode.
3. Register the class in `src/benchmark/main.py`, alongside the current CareerBuilder registration:

   ```python
   from src.benchmark.registry import DATASET_REGISTRY
   from src.loaders.my_loader import MyDataLoader

   DATASET_REGISTRY.register("my_dataset")(MyDataLoader)
   ```

4. Set `loader: my_dataset` and the corresponding arguments under `sources` in `run.yaml`.

As with runners, the registry is populated when the registration code runs. Loaders are currently registered explicitly in `main.py`; defining a class without adding it there is not sufficient.

For a windowed dataset, also provide `window_dates` with `WindowID`, `train_start_date`, `train_end_date`, and `test_end_date`, and preserve `WindowID`, `Split`, and the required fields in users, jobs, and interactions. The slicing logic can be generalized or adapted in the splitter to match the dataset's temporal semantics.

## 8. Change or add evaluation

`BaseEvaluator.evaluate(predictions, data)` receives predictions in the standard format and the run's `RunData`; it should return a flat dictionary of numeric metrics. `RankingMetricsEvaluator`, defined in `src/evaluation/ranking_metrics.py`, is registered as `ranking_metrics` and is currently instantiated directly in `build_executor()`.

To add metrics to the existing evaluator, edit that class. To add a new evaluator, implement `BaseEvaluator`, register it with `EVALUATOR_REGISTRY`, and import the module that defines it before use. The current `main.py` instantiates `RankingMetricsEvaluator` directly, so selecting another evaluator also requires changing `build_executor()` or making the selection configurable; registration alone does not switch the implementation.

Ranking metrics use `data.test_interactions` as ground truth. If the runner returns no predictions, the standard flow does not call the evaluator for that run.

## 9. Outputs and troubleshooting

For each dataset/model pair, `main.py` creates `output_root/<dataset_name>/`. `SingleRunExecutor` writes files directly there; `WindowedExecutor` creates `window_<id>` subfolders. When a runner returns a DataFrame, `recommendations.json` contains that run's recommendations.

`execution_report.json`, beside the `run.yaml` file used, aggregates each run under `metrics`, `failures`, and `timings`. `timings` includes `train_s` and `inference_s` (the preparation time is removed by `main`). The evaluator is instantiated directly in `build_executor()`; registering another implementation does not change which evaluator is used.

## 10. Extension checklist

To add a model:

1. Implement the algorithm in `src/models/<FAMILY>/` when there is reusable model-specific logic.
2. Implement and register a `BaseRunner` in `src/runners/`.
3. Import the runner module in the explicit import block in `src/benchmark/main.py`.
4. Create `src/config/models/<name>.yaml` with `output_root` and `params`.
5. Add `- name: <name>` to `src/config/run.yaml`.

To add a dataset, make the loader return the expected schema and keys, register it in `main.py`, and reference it with `loader` in the YAML file. These steps connect data loading, models, and evaluation through the framework's contracts.
