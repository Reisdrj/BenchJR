# BenchJR

BenchJR compares job recommendation models using resumes and interactions between users and jobs. Its main workflow loads the data, selects single-run or windowed execution, runs the model adapters, and calculates ranking metrics when test ground truth is available.

## Prepare the data

- Place local data files in `data/` or set absolute paths in `src/config/run.yaml`.
- Edit `src/config/run.yaml` to choose datasets and models. Each model needs a configuration file at `src/config/models/<name>.yaml` with at least `output_root`.
- Install the dependencies required by the selected runners in your Python environment. This repository has no `pyproject.toml` or dependency manifest, so `uv sync` is not configured here.

The default CareerBuilder configuration expects `users.tsv`, `jobs.tsv`, `appsn.tsv`, `user_history.tsv`, and `window_dates.tsv` in `data/`. Relative source paths are resolved from the project root.

## Run BenchJR

From the project root, with the required dependencies installed:

```bash
PYTHONPATH=src python -m src.benchmark.main --config config/run.yaml
```

Relative `--config` paths are resolved from `src/`, so `config/run.yaml` points to `src/config/run.yaml`. Each model configuration is also loaded from the `models/` folder beside the run configuration file.

The command writes `src/config/execution_report.json`. Runner artifacts are stored under the `output_root` defined in the model configuration, inside a subfolder named after the dataset. In windowed mode, recommendations are written to `window_<id>/recommendations.json`.

## Documentation

See the [usage and extension guide](docs/guide.md) for configuration and data formats, execution modes, outputs, and instructions for adding loaders or runners.
