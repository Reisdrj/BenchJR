"""Item-based KNN recommender over caller-provided item vectors.

The recommender does not depend on how item vectors were produced. Supply a
mapping from item IDs to one-dimensional numeric vectors. ``fit`` accepts a
``RunData``-like object exposing ``jobs`` and ``train_interactions`` DataFrames.

Example::

    recommender = ItemKNN(
        item_id_col="JobID",
        interaction_user_col="UserID",
        interaction_item_col="JobID",
        k_neighbors=20,
        metric="cosine",
        representations=item_vectors,
    ).fit(run_data)

    recommendations = recommender.recommend(
        user_id="user-123",
        n_recommendations=10,
        candidate_items=run_data.jobs["JobID"],
    )

Only training interactions are used to build user histories. ``run_data.jobs``
provides the item catalog and its vectors; it need not contain vectors itself.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


Metric = Literal["cosine", "euclidean"]
Representations = Mapping[Any, Sequence[float] | np.ndarray]


class ItemKNN:
    """Recommend items similar to those in a user's training history.

    The item vectors determine item-to-item similarity. The user's positive
    training interactions form a profile over those items. Candidate scores
    are a similarity-weighted average over the items in that profile.

    Args:
        representations: Mapping from item IDs to their numeric vectors. The
            vectors may have been produced by any embedding or feature method.
        item_id_col: Item ID column in ``run_data.jobs``.
        interaction_user_col: User ID column in ``train_interactions``.
        interaction_item_col: Item ID column in ``train_interactions``.
        k_neighbors: Maximum number of similar items kept per item.
        metric: ``"cosine"`` uses positive cosine similarities;
            ``"euclidean"`` converts distance to similarity with
            ``1 / (1 + distance)``.
        interaction_value_col: Optional numeric interaction strength. If not
            supplied, each interaction row has strength 1. Repeated user-item
            rows are summed.
        exclude_seen: Exclude items present in the user's training history.
        similarity_batch_size: Number of item vectors compared at once while
            building the neighbor index. Lower this to reduce peak memory.
    """

    def __init__(
        self,
        item_id_col: str = "JobID",
        interaction_user_col: str = "UserID",
        interaction_item_col: str = "JobID",
        k_neighbors: int = 20,
        metric: Metric = "cosine",
        interaction_value_col: Optional[str] = None,
        exclude_seen: bool = True,
        similarity_batch_size: int = 128,
        representations: Optional[Representations] = None,
    ) -> None:
        if k_neighbors <= 0:
            raise ValueError("k_neighbors must be greater than zero")
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be 'cosine' or 'euclidean'")
        if similarity_batch_size <= 0:
            raise ValueError("similarity_batch_size must be greater than zero")

        self.representations: Representations = (
            representations if representations is not None else {}
        )
        self.item_vector_provider = self._item_vector_provider
        self.item_id_col = item_id_col
        self.interaction_user_col = interaction_user_col
        self.interaction_item_col = interaction_item_col
        self.k_neighbors = k_neighbors
        self.metric = metric
        self.interaction_value_col = interaction_value_col
        self.exclude_seen = exclude_seen
        self.similarity_batch_size = similarity_batch_size

        self._item_ids: list[Any] = []
        self._item_to_idx: dict[Any, int] = {}
        self._vectors: Optional[np.ndarray] = None
        self._vector_size: Optional[int] = None
        self._neighbor_indices: list[np.ndarray] = []
        self._neighbor_similarities: list[np.ndarray] = []
        self._interactions: dict[Any, dict[Any, float]] = {}
        self._fitted = False

    def _item_vector_provider(
        self, item_id: Any
    ) -> Optional[Sequence[float] | np.ndarray]:
        """Return an item's vector, or ``None`` when it is unavailable."""
        return self.representations.get(item_id)

    def fit(
        self,
        run_data: Any,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> ItemKNN:
        """Build the item-neighbor index and user histories from ``RunData``.

        ``run_data.jobs`` is the full index catalog: it must include both
        training-history items and recommendable items. When ``candidate_items``
        is provided, each item's top-k neighbors are selected only from that
        candidate set. This prevents non-recommendable historical items from
        consuming the neighbor slots needed by eligible jobs.
        """
        jobs = run_data.jobs
        train_interactions = run_data.train_interactions
        train_jobs = getattr(run_data, "train_jobs", None)


        self._require_columns(jobs, [self.item_id_col], "jobs")
        interaction_columns = [
            self.interaction_user_col,
            self.interaction_item_col,
        ]
        if self.interaction_value_col is not None:
            interaction_columns.append(self.interaction_value_col)
        self._require_columns(
            train_interactions, interaction_columns, "train_interactions"
        )

        id_sources = [jobs[self.item_id_col]]
        if train_jobs is not None:
            id_sources.append(train_jobs[self.item_id_col])
        item_ids = (
            pd.concat(id_sources, ignore_index=True).dropna().drop_duplicates().tolist()
        )
        indexed_item_ids: list[Any] = []
        vectors: list[np.ndarray] = []
        vector_size: Optional[int] = None

        for item_id in item_ids:
            raw_vector = self.item_vector_provider(item_id)
            # Catalog items without a vector cannot participate in KNN or be
            # returned as recommendations.
            if raw_vector is None:
                continue
            vector = np.asarray(raw_vector, dtype=float)
            if vector.ndim != 1 or vector.size == 0:
                raise ValueError(
                    f"Vector for item {item_id!r} must be a non-empty 1D vector"
                )
            if not np.isfinite(vector).all():
                raise ValueError(f"Vector for item {item_id!r} contains non-finite values")
            if vector_size is None:
                vector_size = int(vector.size)
            elif vector.size != vector_size:
                raise ValueError(
                    f"Vector for item {item_id!r} has size {vector.size}; "
                    f"expected {vector_size}"
                )
            indexed_item_ids.append(item_id)
            vectors.append(vector)

        self._item_ids = indexed_item_ids
        self._item_to_idx = {
            item_id: index for index, item_id in enumerate(self._item_ids)
        }
        self._vectors = (
            np.vstack(vectors).astype(float, copy=False)
            if vectors
            else np.empty((0, 0), dtype=float)
        )
        self._vector_size = vector_size
        self._neighbor_indices, self._neighbor_similarities = self._build_neighbors(
            candidate_items
        )
        self._interactions = self._build_interaction_history(train_interactions)
        self._fitted = True
        return self

    def recommend(
        self,
        user_id: Any,
        n_recommendations: int = 20,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> list[tuple[Any, float]]:
        """Return ``(item_id, score)`` pairs, highest score first.

        ``candidate_items`` can restrict results to an eligible subset of the
        catalog, for example jobs available in a particular recommendation
        window. Items with no vector are not in the indexed catalog and cannot
        be returned.
        """
        self._check_fitted()
        if n_recommendations < 0:
            raise ValueError("n_recommendations cannot be negative")
        if n_recommendations == 0 or not self._item_ids:
            return []

        profile = self._interactions.get(user_id, {})
        if not profile:
            return []

        item_count = len(self._item_ids)
        weighted_scores = np.zeros(item_count, dtype=float)
        similarity_weights = np.zeros(item_count, dtype=float)

        for history_item_id, interaction_value in profile.items():
            history_idx = self._item_to_idx.get(history_item_id)
            if history_idx is None:
                # The interacted item may be outside the current jobs catalog
                # or may have no vector, so it cannot provide item neighbors.
                continue

            neighbors = self._neighbor_indices[history_idx]
            similarities = self._neighbor_similarities[history_idx]
            weighted_scores[neighbors] += interaction_value * similarities
            # Normalize by the total similarity mass from profile items, as in
            # the user-based recommender's similarity-weighted score.
            similarity_weights[neighbors] += np.abs(similarities)

        valid = similarity_weights > 0
        scores = np.zeros(item_count, dtype=float)
        scores[valid] = weighted_scores[valid] / similarity_weights[valid]

        if self.exclude_seen:
            for seen_item_id in profile:
                seen_idx = self._item_to_idx.get(seen_item_id)
                if seen_idx is not None:
                    valid[seen_idx] = False

        if candidate_items is not None:
            allowed_indices = {
                self._item_to_idx[item_id]
                for item_id in candidate_items
                if item_id in self._item_to_idx
            }
            candidate_mask = np.zeros(item_count, dtype=bool)
            if allowed_indices:
                candidate_mask[list(allowed_indices)] = True
            valid &= candidate_mask

        candidate_indices = np.flatnonzero(valid)
        if candidate_indices.size == 0:
            return []

        # Stable sort keeps the catalog order for tied scores.
        order = np.argsort(-scores[candidate_indices], kind="stable")
        selected = candidate_indices[order[:n_recommendations]]
        return [
            (self._item_ids[int(index)], float(scores[index]))
            for index in selected
        ]

    def _build_neighbors(
        self,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build a top-k item index in blocks without storing an N-by-N matrix."""
        assert self._vectors is not None
        item_count = len(self._item_ids)
        neighbor_indices: list[np.ndarray] = [
            np.empty(0, dtype=np.int64) for _ in range(item_count)
        ]
        neighbor_similarities: list[np.ndarray] = [
            np.empty(0, dtype=float) for _ in range(item_count)
        ]
        if item_count <= 1:
            return neighbor_indices, neighbor_similarities

        if candidate_items is None:
            candidate_indices = np.arange(item_count, dtype=np.int64)
        else:
            candidate_id_set = set(candidate_items)
            candidate_indices = np.asarray(
                [
                    index
                    for index, item_id in enumerate(self._item_ids)
                    if item_id in candidate_id_set
                ],
                dtype=np.int64,
            )
        if candidate_indices.size == 0:
            return neighbor_indices, neighbor_similarities
        candidate_mask = np.zeros(item_count, dtype=bool)
        candidate_mask[candidate_indices] = True

        vectors = self._vectors
        norms = np.linalg.norm(vectors, axis=1)
        squared_norms = norms * norms

        for start in range(0, item_count, self.similarity_batch_size):
            end = min(start + self.similarity_batch_size, item_count)
            block = vectors[start:end]
            dot_products = block @ vectors.T

            if self.metric == "cosine":
                denominators = norms[start:end, None] * norms[None, :]
                similarities = np.divide(
                    dot_products,
                    denominators,
                    out=np.zeros_like(dot_products, dtype=float),
                    where=denominators > 0,
                )
            else:
                distances_squared = (
                    squared_norms[start:end, None]
                    + squared_norms[None, :]
                    - 2.0 * dot_products
                )
                np.maximum(distances_squared, 0.0, out=distances_squared)
                distances = np.sqrt(distances_squared)
                similarities = 1.0 / (1.0 + distances)

            for local_index in range(end - start):
                item_index = start + local_index
                row = similarities[local_index].copy()
                row[item_index] = 0.0
                # O índice contém itens históricos e candidatos; apenas os
                # candidatos podem ocupar posições no top-k recomendável.
                row[~candidate_mask] = 0.0
                if self.metric == "cosine":
                    eligible = np.flatnonzero(row > 0)
                else:
                    eligible = np.flatnonzero(row > 0)
                if eligible.size == 0:
                    continue

                eligible_scores = row[eligible]
                k = min(self.k_neighbors, eligible.size)
                if eligible.size > k:
                    chosen = np.argpartition(eligible_scores, -k)[-k:]
                    eligible = eligible[chosen]
                    eligible_scores = eligible_scores[chosen]
                order = np.argsort(-eligible_scores, kind="stable")
                neighbor_indices[item_index] = eligible[order].astype(
                    np.int64, copy=False
                )
                neighbor_similarities[item_index] = eligible_scores[order].astype(
                    float, copy=False
                )

        return neighbor_indices, neighbor_similarities

    def _build_interaction_history(
        self,
        interactions: pd.DataFrame,
    ) -> dict[Any, dict[Any, float]]:
        history: dict[Any, dict[Any, float]] = {}
        columns = [self.interaction_user_col, self.interaction_item_col]
        if self.interaction_value_col is not None:
            columns.append(self.interaction_value_col)

        rows = interactions[columns].dropna(
            subset=[self.interaction_user_col, self.interaction_item_col]
        )
        for row in rows.itertuples(index=False, name=None):
            user_id, item_id = row[0], row[1]
            value = 1.0 if self.interaction_value_col is None else float(row[2])
            if not np.isfinite(value):
                raise ValueError("Interaction values must be finite numeric values")
            user_history = history.setdefault(user_id, {})
            user_history[item_id] = user_history.get(item_id, 0.0) + value
        return history

    @staticmethod
    def _require_columns(
        frame: pd.DataFrame,
        required: list[str],
        frame_name: str,
    ) -> None:
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{frame_name} is missing required columns: {missing}")

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit(run_data) before recommend(...)")
