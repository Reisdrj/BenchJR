"""User-based KNN recommender over caller-provided user vectors.

The recommender does not depend on how vectors were produced. Supply a mapping
from user IDs to one-dimensional numeric vectors.
The ``run_data`` argument to ``fit`` is duck-typed and is expected to expose
``train_users`` and ``train_interactions`` DataFrames, as in ``RunData``.

Column names follow the framework convention (``UserID`` / ``JobID``).

Example::

    recommender = UserKNN(
        user_id_col="UserID",
        interaction_user_col="UserID",
        interaction_item_col="JobID",
        k_neighbors=20,
        metric="cosine",
        representations=user_vectors,
    ).fit(run_data)

    recommendations = recommender.recommend(
        user_id=42,
        n_recommendations=10,
        candidate_items=run_data.jobs["JobID"],
    )

Neighbors are drawn only from ``run_data.train_users`` and item scores use
only ``run_data.train_interactions``; test interactions are never read.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Literal, Optional

import numpy as np
import pandas as pd


Metric = Literal["cosine", "euclidean"]


class UserKNN:
    """Recommend items interacted with by vector-nearby users.

    Similarity-weighted scores are normalized by the total similarity of the
    selected neighbors. By default, every training interaction has strength
    1.0. Set ``interaction_value_col`` to use numeric interaction strengths.

    Args:
        representations: Mapping from user IDs to their numeric vectors.
        user_id_col: User ID column in ``run_data.train_users``.
        interaction_user_col: User ID column in ``train_interactions``.
        interaction_item_col: Item ID column in ``train_interactions``.
        k_neighbors: Maximum number of nearest training users to use.
        metric: Vector distance/similarity measure. Cosine similarity ignores
            vector magnitude; Euclidean similarity is ``1 / (1 + distance)``.
        interaction_value_col: Optional numeric column for weighted or
            negative feedback. Repeated user-item rows are summed.
        exclude_seen: Exclude items present in the target user's training
            interactions from recommendations.
    """

    def __init__(
        self,
        user_id_col: str = "UserID",
        interaction_user_col: str = "UserID",
        interaction_item_col: str = "JobID",
        k_neighbors: int = 20,
        metric: Metric = "cosine",
        interaction_value_col: Optional[str] = None,
        exclude_seen: bool = True,
        representations: Optional[dict[Any, np.ndarray]] = None,
    ) -> None:
        if k_neighbors <= 0:
            raise ValueError("k_neighbors must be greater than zero")
        if metric not in ("cosine", "euclidean"):
            raise ValueError("metric must be 'cosine' or 'euclidean'")

        self.representations = representations if representations is not None else {}
        self.vector_provider = self._vector_provider
        self.user_id_col = user_id_col
        self.interaction_user_col = interaction_user_col
        self.interaction_item_col = interaction_item_col
        self.k_neighbors = k_neighbors
        self.metric = metric
        self.interaction_value_col = interaction_value_col
        self.exclude_seen = exclude_seen

        self._user_ids: list[Any] = []
        self._user_to_idx: dict[Any, int] = {}
        self._vectors: Optional[np.ndarray] = None
        self._vector_size: Optional[int] = None
        self._interactions: dict[Any, dict[Any, float]] = {}
        self._fitted = False

    def _vector_provider(self, user_id: Any) -> np.ndarray | None:
        """Return a 1D numeric vector for the given user ID, or None if unavailable."""
        return self.representations.get(user_id)

    def fit(self, run_data: Any) -> UserKNN:
        """Build the neighbor vectors and interaction histories from train data."""
        train_users = run_data.train_users
        train_interactions = run_data.train_interactions

        self._require_columns(train_users, [self.user_id_col], "train_users")
        interaction_columns = [
            self.interaction_user_col,
            self.interaction_item_col,
        ]
        if self.interaction_value_col is not None:
            interaction_columns.append(self.interaction_value_col)
        self._require_columns(
            train_interactions, interaction_columns, "train_interactions"
        )

        ids = train_users[self.user_id_col].dropna().drop_duplicates().tolist()
        user_ids: list[Any] = []
        vectors: list[np.ndarray] = []
        vector_size: Optional[int] = None

        for user_id in ids:
            raw_vector = self.vector_provider(user_id)
            # Missing vectors are allowed in the training population; those
            # users cannot be retrieved as neighbors.
            if raw_vector is None:
                continue
            vector = np.asarray(raw_vector, dtype=float)
            if vector.ndim != 1 or vector.size == 0:
                raise ValueError(
                    f"Vector for user {user_id!r} must be a non-empty 1D vector"
                )
            if not np.isfinite(vector).all():
                raise ValueError(f"Vector for user {user_id!r} contains non-finite values")
            if vector_size is None:
                vector_size = int(vector.size)
            elif vector.size != vector_size:
                raise ValueError(
                    f"Vector for user {user_id!r} has size {vector.size}; "
                    f"expected {vector_size}"
                )
            user_ids.append(user_id)
            vectors.append(vector)

        self._user_ids = user_ids
        self._user_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
        self._vectors = (
            np.vstack(vectors).astype(float, copy=False)
            if vectors
            else np.empty((0, 0), dtype=float)
        )
        self._vector_size = vector_size
        self._interactions = self._build_interaction_history(train_interactions)
        self._fitted = True
        return self

    def recommend(
        self,
        user_id: Any,
        n_recommendations: int = 10,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> list[tuple[Any, float]]:
        """Return ``(item_id, score)`` pairs ordered from highest score down.

        The target user's vector may come from outside ``train_users`` (for
        example, ``run_data.test_users``); it is retrieved through the same
        provider. Only training interactions are used to produce item scores.
        ``candidate_items`` optionally restricts recommendations to an eligible
        catalog subset. Returns ``[]`` when the target user has no vector or
        no usable neighbors.
        """
        self._check_fitted()
        if n_recommendations < 0:
            raise ValueError("n_recommendations cannot be negative")
        if n_recommendations == 0 or self._vectors is None or not len(self._user_ids):
            return []

        target_vector = self._get_target_vector(user_id)
        if target_vector is None:
            return []

        neighbor_indices, similarities = self._find_neighbors(user_id, target_vector)
        if not neighbor_indices:
            return []

        weighted_scores: defaultdict[Any, float] = defaultdict(float)
        total_neighbor_weight = float(sum(similarities))
        if total_neighbor_weight <= 0:
            return []

        for index, similarity in zip(neighbor_indices, similarities):
            neighbor_id = self._user_ids[index]
            for item_id, value in self._interactions.get(neighbor_id, {}).items():
                weighted_scores[item_id] += similarity * value

        seen_items = self._interactions.get(user_id, {}) if self.exclude_seen else {}
        allowed_items = set(candidate_items) if candidate_items is not None else None
        ranked = [
            (item_id, score / total_neighbor_weight)
            for item_id, score in weighted_scores.items()
            if item_id not in seen_items
            and (allowed_items is None or item_id in allowed_items)
        ]
        # Python's sort is stable, so equal scores retain candidate encounter order.
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        return ranked[:n_recommendations]

    def _get_target_vector(self, user_id: Any) -> Optional[np.ndarray]:
        """Return the target user's validated vector, or None if unavailable."""
        raw_vector = self.vector_provider(user_id)
        if raw_vector is None:
            return None
        vector = np.asarray(raw_vector, dtype=float)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(
                f"Vector for user {user_id!r} must be a non-empty 1D vector"
            )
        if not np.isfinite(vector).all():
            raise ValueError(f"Vector for user {user_id!r} contains non-finite values")
        if self._vector_size is not None and vector.size != self._vector_size:
            raise ValueError(
                f"Vector for user {user_id!r} has size {vector.size}; "
                f"expected {self._vector_size}"
            )
        return vector

    def _find_neighbors(
        self,
        target_user_id: Any,
        target_vector: np.ndarray,
    ) -> tuple[list[int], list[float]]:
        assert self._vectors is not None

        if self.metric == "cosine":
            target_norm = float(np.linalg.norm(target_vector))
            matrix_norms = np.linalg.norm(self._vectors, axis=1)
            denominator = matrix_norms * target_norm
            dots = self._vectors @ target_vector
            similarities = np.divide(
                dots,
                denominator,
                out=np.zeros_like(dots, dtype=float),
                where=denominator > 0,
            )
            # Negative/zero cosine neighbors do not represent similar users.
            valid = similarities > 0
        else:
            distances = np.linalg.norm(self._vectors - target_vector, axis=1)
            similarities = 1.0 / (1.0 + distances)
            valid = np.ones(len(similarities), dtype=bool)

        # A user is never their own neighbor.
        target_idx = self._user_to_idx.get(target_user_id)
        if target_idx is not None:
            valid[target_idx] = False

        candidates = np.flatnonzero(valid)
        if candidates.size == 0:
            return [], []

        # Stable sort keeps catalog order for tied similarities.
        order = np.argsort(-similarities[candidates], kind="stable")
        selected = candidates[order[: self.k_neighbors]]
        return (
            [int(index) for index in selected],
            [float(similarities[index]) for index in selected],
        )

    def _build_interaction_history(
        self,
        interactions: pd.DataFrame,
    ) -> dict[Any, dict[Any, float]]:
        history: defaultdict[Any, defaultdict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )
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
            history[user_id][item_id] += value

        return {user_id: dict(items) for user_id, items in history.items()}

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