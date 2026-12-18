"""Benchmark adapter for SessionAutoencoderKNN.

This file follows the BaseRunner contract used by the benchmark project and
returns predictions as a DataFrame with UserID, JobID, and score columns.
Place this adapter and session_autoencoder_knn.py on the project's PYTHONPATH.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner

# if __package__:
#     from ..models.AUTOENCODER.session_autoencoder_knn import SessionAutoencoderKNN, SessionKNNConfig
# else:
from src.models.AUTOENCODER.session_autoencoder_knn import SessionAutoencoderKNN, SessionKNNConfig


@MODEL_REGISTRY.register("autoencoder")
class SessionAutoencoderKNNRunner(BaseRunner):
    """Adapt the standalone recommender to the benchmark's fit/predict API.

    Expected RunData fields: train_interactions, test_interactions (optional),
    test_users (optional), and jobs. Interactions use UserID and JobID by
    default. With no timestamps/session IDs, each user's train interactions
    form one unordered profile; candidate sessions are therefore retrieved
    from any item in that profile.
    """

    OUTPUT_COLUMNS = ["UserID", "JobID", "score"]

    def __init__(self, params: dict[str, Any]):
        super().__init__(params)
        self.model: SessionAutoencoderKNN | None = None
        self.train_profiles: dict[Any, list[Any]] = {}

    def fit(self, data, output_dir: Path) -> None:
        del output_dir  # This model keeps its fitted state in memory.
        user_col = self.params.get("interaction_user_col", "UserID")
        item_col = self.params.get("interaction_item_col", "JobID")
        train = getattr(data, "train_interactions", None)
        if train is None:
            raise AttributeError("RunData must provide train_interactions")
        self._require_columns(train, {user_col, item_col}, "train_interactions")

        profiles = self._group_interactions(train, user_col, item_col)
        if not profiles:
            raise ValueError("train_interactions contains no non-empty user profiles")
        self.train_profiles = profiles

        config_values = {
            "variant": self.params.get("variant", "vae"),
            "representation": self.params.get("representation", "interaction"),
            "max_items": self.params.get("max_items", 25),
            # With no reliable ordering in apps.tsv, any known input item can
            # seed the neighborhood rather than arbitrarily selecting a last one.
            "candidate_strategy": self.params.get(
                "candidate_strategy", "any_input_item"
            ),
            "latent_dim": self.params.get("latent_dim", 100),
            "hidden_dim": self.params.get("hidden_dim", 256),
            "attention": self.params.get("attention", False),
            "epochs": self.params.get("epochs", 50),
            "batch_size": self.params.get("batch_size", 256),
            "learning_rate": self.params.get("learning_rate"),
            "dae_noise_std": self.params.get("dae_noise_std", 0.5),
            "activity_l2": self.params.get("activity_l2", 1e-4),
            "early_stopping_patience": self.params.get(
                "early_stopping_patience", 2
            ),
            "min_delta": self.params.get("min_delta", 0.0),
            "n_neighbors": self.params.get(
                "n_neighbors", self.params.get("k_neighbors", 100)
            ),
            "recommendation_size": self.params.get(
                "n_recommendations", self.params.get("top_k", 20)
            ),
            "reminder_ratio": self.params.get("reminder_ratio", 0.0),
            "reminder_location": self.params.get("reminder_location", "none"),
            "seed": self.params.get("seed", 7),
            "device": self.params.get("device"),
        }
        config = SessionKNNConfig(**config_values)
        self.model = SessionAutoencoderKNN(config)
        self.model.fit(
            profiles,
            validation_sessions=self.params.get("validation_sessions"),
            item_features=self.params.get("item_features"),
        )

    def predict(self, data, output_dir: Path) -> pd.DataFrame:
        del output_dir
        if self.model is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        user_col = self.params.get("interaction_user_col", "UserID")
        item_col = self.params.get("interaction_item_col", "JobID")
        job_id_col = self.params.get("job_id_col", item_col)
        test_user_ids = self._test_user_ids(data, user_col)

        jobs = getattr(data, "jobs", None)
        if jobs is None:
            raise AttributeError("RunData must provide jobs")
        self._require_columns(jobs, {job_id_col}, "jobs")
        eligible_jobs = jobs[job_id_col].dropna().drop_duplicates().tolist()
        n_recommendations = self.params.get(
            "n_recommendations", self.params.get("top_k", 20)
        )
        exclude_seen = self.params.get("exclude_seen", True)

        rows: list[dict[str, Any]] = []
        for user_id in test_user_ids:
            # Only train interactions form the query profile. Test interactions
            # identify the evaluation cohort; their JobIDs are never input.
            input_items = self.train_profiles.get(user_id, [])
            if not input_items:
                continue  # cold-start users need a separate content-based path

            scored = self.model.recommend_scored(
                input_items,
                cutoff=n_recommendations,
                candidate_items=eligible_jobs,
                exclude_seen=exclude_seen,
                exclude_session_id=user_id,
            )
            rows.extend(
                {"UserID": user_id, "JobID": job_id, "score": float(score)}
                for job_id, score in scored
            )

        return pd.DataFrame(rows, columns=self.OUTPUT_COLUMNS)

    def _test_user_ids(self, data, user_col: str) -> list[Any]:
        test_users = getattr(data, "test_users", None)
        if test_users is not None and user_col in test_users.columns:
            return test_users[user_col].dropna().drop_duplicates().tolist()

        test_interactions = getattr(data, "test_interactions", None)
        if test_interactions is not None and user_col in test_interactions.columns:
            return test_interactions[user_col].dropna().drop_duplicates().tolist()
        raise AttributeError(
            "RunData must provide test_users or test_interactions with UserID"
        )

    @staticmethod
    def _group_interactions(
        interactions: pd.DataFrame, user_col: str, item_col: str
    ) -> dict[Any, list[Any]]:
        clean = interactions[[user_col, item_col]].dropna(subset=[user_col, item_col])
        return {
            user_id: group[item_col].tolist()
            for user_id, group in clean.groupby(user_col, sort=False)
        }

    @staticmethod
    def _require_columns(
        frame: pd.DataFrame, columns: set[str], frame_name: str
    ) -> None:
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{frame_name} is missing columns: {sorted(missing)}")

