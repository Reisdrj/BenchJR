"""
Executores: orquestram runner + dataset + (opcional) evaluator.

SingleRunExecutor roda o dataset inteiro de uma vez; WindowedExecutor roda
uma vez por window (career_builder). Ambos usam a mesma interface de runner
(BaseRunner.run) e o mesmo helper de execução (`_run_once`) — o
comportamento fail-soft (uma window falhar não derruba as outras) que antes
só existia dentro do loop de `run_career_builder` agora vale para qualquer
executor, inclusive um k-fold cross-validation futuro, sem duplicar código.
"""
from __future__ import annotations

import logging
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.data.run_data import RunData
from evaluation.base import BaseEvaluator
# from ..registry import MODEL_REGISTRY
from src.benchmark.registry import MODEL_REGISTRY
from src.loaders.window_splitter import WindowSplitter

logger = logging.getLogger(__name__)

@dataclass
class ExecutionReport:
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    failures: Dict[str, str] = field(default_factory=dict)
    timings: Dict[str, Dict[str, float]] = field(default_factory=dict)  # run_id -> tempos

    def _format_timings(self) -> Dict[str, Any]:
        keys = ("train_s", "inference_s")
        ok = {k: v for k, v in self.timings.items() if k not in self.failures}
        if list(ok) == ["default"]:  # single-run
            return {k: ok["default"][k] for k in keys if k in ok["default"]}
        total = {k: sum(t.get(k, 0.0) for t in ok.values()) for k in keys}
        n = max(len(ok), 1)
        return {
            "per_window": [
                {"window": w, **{k: t[k] for k in keys if k in t}} for w, t in ok.items()
            ],
            "total": total,
            "mean": {k: total[k] / n for k in keys},
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics,
            "failures": self.failures,
            "timings": self._format_timings(),
        }
    
class BaseExecutor(ABC):
    def __init__(
        self,
        model_name: str,
        params: Dict[str, Any],
        output_root: Path,
        evaluator: Optional[BaseEvaluator] = None,
    ):
        self.runner_cls = MODEL_REGISTRY.get(model_name)
        self.params = params
        self.output_root = output_root
        self.evaluator = evaluator

    @abstractmethod
    def execute(self, dataset: Dict[str, pd.DataFrame]) -> ExecutionReport:
        ...

    def _run_once(self, run_id: str, data: RunData, output_dir: Path, report: ExecutionReport) -> None:
        """Instancia um runner novo (evita estado vazado entre execuções),
        roda, avalia se houver evaluator, e registra falha sem interromper
        o restante — fail-soft, preservado do código original."""
        try:
            runner = self.runner_cls(self.params)
            predictions = runner.run(data, output_dir)
            report.timings[run_id] = dict(runner.timings)   # <- linha nova
            if predictions is not None:
                predictions.to_json(output_dir / "recommendations.json", orient="records", indent=2)
                if self.evaluator is not None:
                    report.metrics[run_id] = self.evaluator.evaluate(predictions, data)
        except Exception as exc:  # noqa: BLE001 — fail-soft intencional (ver decisão de design original)
            logger.error("[%s] falhou: %s", run_id, exc)
            logger.debug(traceback.format_exc())
            report.failures[run_id] = str(exc)


class SingleRunExecutor(BaseExecutor):
    """Roda o dataset inteiro de uma vez (sem separação em windows)."""

    def execute(self, dataset: Dict[str, pd.DataFrame]) -> ExecutionReport:
        report = ExecutionReport()
        data = RunData(users=dataset["resumes"], jobs=dataset["jobs"], train_interactions=dataset["interactions"])
        self._run_once("default", data, self.output_root, report)
        return report


class WindowedExecutor(BaseExecutor):
    """Roda o modelo uma vez por window (ex.: career_builder)."""

    def __init__(self, splitter: WindowSplitter, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.splitter = splitter

    def execute(self, dataset: Dict[str, pd.DataFrame]) -> ExecutionReport:
        report = ExecutionReport()
        windows = self.splitter.available_windows()
        logger.info("%d window(s) a processar: %s", len(windows), windows)

        for window_id in windows:
            logger.info("── window %s ──", window_id)
            try:
                window = self.splitter.get_window(window_id)
            except Exception as exc:  # noqa: BLE001 — fail-soft também na montagem da window
                logger.error("[window %s] falhou ao montar a window: %s", window_id, exc)
                logger.debug(traceback.format_exc())
                report.failures[str(window_id)] = str(exc)
                continue

            # Separa interações da window por Split
            train_interactions = window.interactions[window.interactions["Split"].str.lower() == "train"]
            test_interactions  = window.interactions[window.interactions["Split"].str.lower() == "test"]

            data = RunData(
                users=pd.concat([window.train_users, window.test_users], ignore_index=True),
                jobs=window.eligible_jobs,
                train_interactions=train_interactions.reset_index(drop=True),
                train_users=window.train_users,
                test_users=window.test_users,
                test_interactions=test_interactions.reset_index(drop=True),  # ← adicionar
            )

            output_dir = self.output_root / f"window_{window_id}"
            self._run_once(str(window_id), data, output_dir, report)

        n_ok = len(windows) - len(report.failures)
        logger.info("%d/%d window(s) concluída(s) com sucesso.", n_ok, len(windows))
        if report.failures:
            logger.error("Windows com falha: %s", report.failures)
        return report
