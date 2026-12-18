"""Adapter do baseline Most Popular para o contrato do benchmark."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.benchmark.registry import MODEL_REGISTRY
from src.data.run_data import RunData
from runners.base import BaseRunner
from src.models.POPULAR.most_popular import MostPopularRecommender


@MODEL_REGISTRY.register("most_popular")
class MostPopularRunner(BaseRunner):
    """Recomenda vagas mais populares no treino para cada usuário de teste."""

    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self.model: MostPopularRecommender | None = None

    def fit(self, data: RunData, output_dir: Path) -> None:
        del output_dir  # O baseline não persiste estado treinado.
        self.model = MostPopularRecommender(
            user_col=self.params.get("interaction_user_col", "UserID"),
            item_col=self.params.get("interaction_item_col", "JobID"),
        ).fit(data.train_interactions)

    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        del output_dir
        if self.model is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        user_col = self.params.get("user_id_col", "UserID")
        item_col = self.params.get("item_id_col", "JobID")
        n_recommendations = self.params.get(
            "n_recommendations", self.params.get("top_k", 20)
        )
        exclude_seen = self.params.get("exclude_seen", True)

        if user_col not in data.test_users.columns:
            raise ValueError(f"test_users sem a coluna de usuário {user_col!r}.")
        if item_col not in data.jobs.columns:
            raise ValueError(f"jobs sem a coluna de vaga {item_col!r}.")

        user_ids = data.test_users[user_col].dropna().drop_duplicates().tolist()
        candidate_items = data.jobs[item_col].dropna().drop_duplicates().tolist()

        rows = []
        for user_id in user_ids:
            rows.extend(
                {
                    "UserID": user_id,
                    "JobID": job_id,
                    "score": score,
                }
                for job_id, score in self.model.recommend(
                    user_id=user_id,
                    candidate_items=candidate_items,
                    n_recommendations=n_recommendations,
                    exclude_seen=exclude_seen,
                )
            )

        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])
