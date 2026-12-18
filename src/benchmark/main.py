# Entry point do framework.

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict
from itertools import product


# from config import SRC_ROOT, load_config
from src.benchmark.config import SRC_ROOT, load_config
from src.evaluation.ranking_metrics import RankingMetricsEvaluator
from exec.executors import BaseExecutor, SingleRunExecutor, WindowedExecutor
from .registry import DATASET_REGISTRY
from src.loaders.career_builder_loader import CareerBuilderDataLoader
from src.loaders.window_splitter import WindowSplitter
import time  # junto dos outros imports

# Importa todos os runners para que se registrem no MODEL_REGISTRY #
import runners.dpgnn_runner
import runners.glrec_runner
import runners.ensemble_runner
import runners.careerBERT_runner
import runners.itemknn_runner
import runners.userknn_runner
import runners.autoencoderknn_runner
import runners.nmf_runner
import runners.cosine_runner
import runners.lightgcn_runner
import runners.lightfm_runner
import runners.most_popular_runner
# ============================================== #

import torch

def get_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")

    for i in range(torch.cuda.device_count()):
        try:
            device = torch.device(f"cuda:{i}")

            # Testa se a GPU consegue executar operações
            x = torch.tensor([1.0], device=device)
            y = x * 2
            torch.cuda.synchronize(i)

            print(f"GPU selecionada: {i} ({torch.cuda.get_device_name(i)})")
            return device

        except Exception as e:
            print(f"GPU {i} indisponível: {e}")

    return torch.device("cpu")


DEVICE = get_device()

DATASET_REGISTRY.register("career_builder")(CareerBuilderDataLoader)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def _keep_train_inference(timings: Dict[str, Any]) -> Dict[str, Any]:
    """Mantém só train_s e inference_s, tanto no formato single-run
    (dict plano) quanto no windowed (per_window / total / mean)."""
    keys = ("train_s", "inference_s")
    out: Dict[str, Any] = {}
    for name, value in timings.items():
        if name == "per_window":
            out[name] = [
                {"window": w.get("window"), **{k: w[k] for k in keys if k in w}}
                for w in value
            ]
        elif isinstance(value, dict):  # total, mean
            out[name] = {k: value[k] for k in keys if k in value}
        elif name in keys:  # single-run
            out[name] = value
    return out


def build_dataset(dataset_cfg: Dict[str, Any]) -> Dict[str, Any]:
    loader_cls = DATASET_REGISTRY.get(dataset_cfg["loader"])
    loader = loader_cls(**dataset_cfg["sources"])
    return loader.load_all()


def build_executor(model_cfg: Dict[str, Any], dataset: Dict[str, Any]) -> BaseExecutor:
    """Decide single-run vs. windowed a partir do que o dataset carregado
    realmente expõe ('window_dates'), não de uma lista fixa de nomes de
    dataset — um dataset novo com windows passa a funcionar sem editar
    este arquivo (no original, `DATASETS_WITH_WINDOWS` exigia isso, e
    qualquer dataset fora dela caía num NotImplementedError mesmo quando
    havia um runner pronto para rodá-lo em modo single-run)."""
    output_root = Path(model_cfg["output_root"])
    params = dict(model_cfg.get("params", {}) or {})

    if "model_dir" in model_cfg:
        params["model_dir"] = model_cfg["model_dir"]
    evaluator = RankingMetricsEvaluator()

    if "window_dates" in dataset:
        splitter = WindowSplitter(
            users=dataset["resumes"],
            jobs=dataset["jobs"],
            interactions=dataset["interactions"],
            window_dates=dataset["window_dates"],
        )
        return WindowedExecutor(
            splitter=splitter,
            model_name=model_cfg["name"],
            params=params,
            output_root=output_root,
            evaluator=evaluator,
        )

    return SingleRunExecutor(
        model_name=model_cfg["name"],
        params=params,
        output_root=output_root,
        evaluator=evaluator,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "Caminho para o config de execução (ex: config/run.yaml). Se "
            "relativo, é resolvido a partir de SRC_ROOT — funciona igual "
            "não importa o cwd de onde `uv run` foi chamado. O config "
            "específico do modelo é carregado automaticamente de "
            "'<pasta deste arquivo>/models/<model.name>.yaml'."
        ),
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = SRC_ROOT / config_path

    cfg = load_config(config_path)
    all_reports = {}

    # for ds_cfg, model_cfg in product(cfg["datasets"], cfg["models"]):
    #     combo_name = f"{ds_cfg['name']}/{model_cfg['name']}"
    #     logger.info("══ %s ══", combo_name)

    #     combo_output = Path(model_cfg["output_root"]) / ds_cfg["name"]
    #     model_cfg_for_run = {**model_cfg, "output_root": str(combo_output)}

    #     dataset = build_dataset(ds_cfg)
    #     executor = build_executor(model_cfg_for_run, dataset)
    #     all_reports[combo_name] = executor.execute(dataset).as_dict()

    for ds_cfg, model_cfg in product(cfg["datasets"], cfg["models"]):
        combo_name = f"{ds_cfg['name']}/{model_cfg['name']}"
        logger.info("══ %s ══", combo_name)

        combo_output = Path(model_cfg["output_root"]) / ds_cfg["name"]
        model_cfg_for_run = {**model_cfg, "output_root": str(combo_output)}

        dataset = build_dataset(ds_cfg)
        executor = build_executor(model_cfg_for_run, dataset)

        report = executor.execute(dataset).as_dict()
        report["timings"] = _keep_train_inference(report.get("timings", {}))
        if not report["timings"]:
            logger.warning("[%s] nenhum tempo registrado", combo_name)
        all_reports[combo_name] = report

    report_path = config_path.parent / "execution_report_cosine.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False))
    logger.info("Relatório salvo em %s", report_path)


if __name__ == "__main__":
    main()