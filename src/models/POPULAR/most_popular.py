"""Baseline de recomendação por popularidade global.

A popularidade de uma vaga é o número de usuários distintos que interagiram
com ela no conjunto de treino. O modelo não usa interações de teste e pode
pontuar usuários sem histórico, pois o ranking é global.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import pandas as pd


class MostPopularRecommender:
    """Ordena vagas candidatas por número de usuários no treino."""

    def __init__(
        self,
        user_col: str = "UserID",
        item_col: str = "JobID",
    ) -> None:
        self.user_col = user_col
        self.item_col = item_col
        self.popularity_: dict[Any, int] = {}
        self.seen_by_user_: dict[Any, set[Any]] = {}
        self._fitted = False

    def fit(self, interactions: pd.DataFrame) -> MostPopularRecommender:
        """Estima popularidade somente com as interações fornecidas (treino)."""
        required = {self.user_col, self.item_col}
        missing = required.difference(interactions.columns)
        if missing:
            raise ValueError(
                f"interactions sem colunas obrigatórias: {sorted(missing)}"
            )

        pairs = (
            interactions[[self.user_col, self.item_col]]
            .dropna(subset=[self.user_col, self.item_col])
            .drop_duplicates()
        )

        self.popularity_ = (
            pairs.groupby(self.item_col)[self.user_col]
            .nunique()
            .astype(int)
            .to_dict()
        )

        seen: dict[Any, set[Any]] = defaultdict(set)
        for user_id, item_id in pairs.itertuples(index=False, name=None):
            seen[user_id].add(item_id)
        self.seen_by_user_ = dict(seen)
        self._fitted = True
        return self

    def recommend(
        self,
        user_id: Any,
        candidate_items: Iterable[Any],
        n_recommendations: int = 20,
        exclude_seen: bool = True,
    ) -> list[tuple[Any, float]]:
        """Retorna ``(JobID, score)`` em ordem decrescente de popularidade.

        Empates são resolvidos pelo ID textual da vaga para manter o resultado
        determinístico, mesmo quando a ordem do catálogo muda.
        """
        if not self._fitted:
            raise RuntimeError("O modelo precisa executar fit() antes de recommend().")
        if n_recommendations < 0:
            raise ValueError("n_recommendations não pode ser negativo.")
        if n_recommendations == 0:
            return []

        candidates = list(dict.fromkeys(candidate_items))
        if exclude_seen:
            seen = self.seen_by_user_.get(user_id, set())
            candidates = [item for item in candidates if item not in seen]

        candidates.sort(key=lambda item: (-self.popularity_.get(item, 0), str(item)))
        return [
            (item, float(self.popularity_.get(item, 0)))
            for item in candidates[:n_recommendations]
        ]
