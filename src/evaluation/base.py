"""
Interface de avaliação, desacoplada de qualquer runner específico.

Qualquer BaseRunner que devolva um DataFrame[user_id, job_id, score] pode
ser avaliado por qualquer BaseEvaluator registrado aqui — adicionar uma
métrica nova não exige tocar em runners/ nem em execution/, e trocar de
avaliador não exige tocar no modelo.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import pandas as pd

from src.data.run_data import RunData


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, predictions: pd.DataFrame, data: RunData) -> Dict[str, float]:
        """Recebe as previsões do runner (user_id, job_id, score) e o
        RunData da execução (que carrega o ground-truth em
        `data.test_interactions`, quando disponível) e devolve um dict de
        métricas nomeadas."""
