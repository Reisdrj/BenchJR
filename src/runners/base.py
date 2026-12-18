"""
Contrato comum a qualquer modelo plugado no framework.

O template method `run()` fixa a sequência prepare -> fit -> predict ->
cleanup uma única vez; cada runner concreto (DPGNN, GLRec, ou um modelo
futuro) só implementa os passos que fazem sentido para ele. É isso que
elimina a necessidade de um `if model_name == "glrec": ...` dentro do loop
de execução: tanto a execução única quanto a execução por window chamam
exatamente a mesma interface, sem saber qual modelo está por trás.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterator, Optional
from contextlib import contextmanager
import pandas as pd
import time
from src.data.run_data import RunData

def _cuda_sync() -> None:
    """Sem isso, kernels assíncronos de GPU fazem o timer parar antes do
    trabalho terminar. Não assume que torch está instalado."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()

class BaseRunner(ABC):
    def __init__(self, params: Dict[str, Any]):
        self.params = params
        self.timings: Dict[str, float] = {}   # <- linha nova

    def prepare(self, data: RunData, output_dir: Path) -> None:
        """Pré-processa/exporta os dados para o formato exigido pelo modelo.
        No-op por padrão — nem todo modelo precisa de uma etapa de export."""
        return None

    @contextmanager
    def _timed(self, key: str) -> Iterator[None]:
        _cuda_sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            _cuda_sync()
            self.timings[key] = time.perf_counter() - start


    @abstractmethod
    def fit(self, data: RunData, output_dir: Path) -> None:
        """Treina (ou, para baselines, prepara) o modelo."""

    def predict(self, data: RunData, output_dir: Path) -> Optional[pd.DataFrame]:
        """Gera scores de ranking como DataFrame[user_id, job_id, score].
        Retorna None quando o próprio modelo cuida de avaliação/artefatos
        internamente (ex.: DPGNN, cujo `main_process` já treina e avalia
        sem devolver nada ao framework)."""
        return None

    def cleanup(self) -> None:
        """Hook chamado ao final de cada execução (single-run ou por
        window). Por padrão libera memória de GPU, sem assumir que torch
        está instalado — modelos que não usam GPU não pagam esse custo de
        dependência."""
        import gc

        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def run(self, data: RunData, output_dir: Path) -> Optional[pd.DataFrame]:
        self.timings = {}  # reset a cada execução (importante no modo windowed)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            with self._timed("prepare_s"):
                self.prepare(data, output_dir)
            with self._timed("train_s"):
                self.fit(data, output_dir)
            with self._timed("inference_s"):
                scores = self.predict(data, output_dir)
            return scores
        finally:
            self.cleanup()
