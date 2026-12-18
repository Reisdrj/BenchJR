"""
Carregamento de configuração.

Estrutura em dois níveis, preservada do código original:

    config/run.yaml            → dataset (sources) + qual modelo rodar (só o nome)
    config/models/<name>.yaml  → peculiaridades daquele modelo (output_root, params)

`load_config` junta os dois automaticamente a partir de `model.name`, para
que build_dataset()/executores não precisem saber que os dados vieram de
dois arquivos.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import yaml

# SRC_ROOT/PROJECT_ROOT ficam relativos a este arquivo, exatamente como no
# main.py original (config.py deve morar na mesma pasta em que main.py
# morava antes do refactor, ao lado de utils/ e models/).
SRC_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = SRC_ROOT.parent


def _read_structured_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config não encontrado: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        return yaml.safe_load(text)
    if path.suffix.lower() == ".json":
        return json.loads(text)
    raise ValueError(f"Formato de config não suportado: {path.suffix} (use .yaml ou .json)")


def _resolve_path(value: Any) -> Any:
    """Resolve um caminho relativo do config contra PROJECT_ROOT, para que
    `uv run <entrypoint> --config config/run.yaml` funcione igual não
    importa o cwd de onde foi chamado. Valores não-string passam direto."""
    if not isinstance(value, str):
        return value
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    run_path = Path(path)
    run_cfg = _read_structured_file(run_path)

    # Normaliza singular → lista (compatibilidade com o formato antigo)
    raw_datasets = run_cfg.get("datasets") or [run_cfg["dataset"]]
    raw_models   = run_cfg.get("models")   or [run_cfg["model"]]

    datasets = []
    for ds_cfg in raw_datasets:
        ds = dict(ds_cfg)
        ds["sources"] = {k: _resolve_path(v) for k, v in ds.get("sources", {}).items()}
        datasets.append(ds)

    models = []
    for model_entry in raw_models:
        model_name = model_entry["name"]
        model_config_path = run_path.parent / "models" / f"{model_name}.yaml"
        if not model_config_path.exists():
            model_config_path = run_path.parent / "models" / f"{model_name}.json"
        model_extra = _read_structured_file(model_config_path)
        merged = {"name": model_name, **model_extra}
        if "output_root" in merged:
            merged["output_root"] = str(_resolve_path(merged["output_root"]))
        models.append(merged)

    return {"datasets": datasets, "models": models}
