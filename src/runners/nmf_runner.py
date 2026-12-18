from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.benchmark.registry import MODEL_REGISTRY
from src.data.run_data import RunData
from src.models.NMF.nfm import NMFRecommender
from runners.base import BaseRunner


class NoTrainingFeedbackError(ValueError):
    """Não há interações de treino utilizáveis."""


@MODEL_REGISTRY.register("nmf")
class NMFRunner(BaseRunner):
    """NMF sobre a matriz binária usuário × vaga.

    Cold-start (o NMF só tem fatores para quem aparece no treino):
    - usuário de teste sem interações de treino: ranking por popularidade;
    - vaga candidata ausente do treino: escore 0 (fica abaixo das demais).

    Params (self.params): top_k, n_components, init, solver, beta_loss, alpha_W,
    alpha_H, l1_ratio, max_iter, tol, random_state, include_test_user_history,
    exclude_seen, batch_size.
    """

    def fit(self, data: RunData, output_dir: Path) -> None:
        p = self.params
        interactions = self._training_interactions(data)
        if interactions.empty:
            raise NoTrainingFeedbackError(
                "Nenhuma candidatura de treino a vagas visíveis no período de "
                "treino. O NMF não tem feedback."
            )

        self.model_ = NMFRecommender(
            n_components=p.get("n_components", 32),
            init=p.get("init", "nndsvda"),
            solver=p.get("solver", "cd"),
            beta_loss=p.get("beta_loss", "frobenius"),
            alpha_W=p.get("alpha_W", 0.01),
            alpha_H=p.get("alpha_H", "same"),
            l1_ratio=p.get("l1_ratio", 0.0),
            max_iter=p.get("max_iter", 500),
            tol=p.get("tol", 1e-4),
            random_state=p.get("random_state", 0),
        ).fit(interactions)

        m = self.model_
        n_users, n_jobs = m.X_.shape
        print(
            f"NMF k={m.n_components_} sobre matriz {n_users}×{n_jobs} "
            f"({m.X_.nnz} candidaturas); {m.n_iter_} iterações, "
            f"erro de reconstrução {m.reconstruction_err_:.4f}"
            + ("" if m.converged_ else " (não convergiu em max_iter)")
            + "."
        )

    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        if getattr(self, "model_", None) is None:
            self.fit(data, output_dir)
        model: NMFRecommender = self.model_

        top_k = self.params.get("top_k", 20)
        batch_size = self.params.get("batch_size", 256)
        exclude_seen = self.params.get("exclude_seen", False)
        random_state = self.params.get("random_state", 0)

        # data.jobs já vem filtrado pelo executor
        candidate_jobs = data.jobs["JobID"].dropna().drop_duplicates().tolist()
        test_ids = data.test_users["UserID"].dropna().drop_duplicates().tolist()
        if not candidate_jobs:
            raise ValueError("Nenhuma vaga candidata disponível.")
        if not test_ids:
            raise ValueError("Sem usuários de teste.")

        known_jobs = model.known_job_mask(candidate_jobs)
        warm_ids = [u for u in test_ids if model.knows_user(u)]
        cold_ids = [u for u in test_ids if not model.knows_user(u)]
        print(
            f"Cobertura: {int(known_jobs.sum())}/{len(candidate_jobs)} vagas candidatas "
            f"com fatores; {len(warm_ids)}/{len(test_ids)} usuários de teste com histórico "
            f"({len(cold_ids)} serão ranqueados por popularidade)."
        )

        # Desempate determinístico e igual para todos os usuários
        tiebreak = np.random.default_rng(random_state).random(len(candidate_jobs)) * 1e-12
        position = {job_id: i for i, job_id in enumerate(candidate_jobs)}
        job_array = np.array(candidate_jobs)
        job_factors = model.job_factors(candidate_jobs)

        out: dict[str, list[Any]] = {"UserID": [], "JobID": [], "score": []}

        def add(user_id: Any, order: np.ndarray, scores: np.ndarray) -> None:
            out["UserID"].extend([user_id] * len(order))
            out["JobID"].extend(job_array[order].tolist())
            out["score"].extend(scores[order].astype(float).tolist())

        for start in tqdm(
            range(0, len(warm_ids), batch_size), desc="Processando usuários de teste..."
        ):
            batch = warm_ids[start : start + batch_size]
            batch_scores = model.user_factors(batch) @ job_factors
            for user_id, scores in zip(batch, batch_scores):
                if exclude_seen:
                    for job_id in model.seen_jobs(user_id):
                        if job_id in position:
                            scores[position[job_id]] = -np.inf
                add(user_id, self._top_k(scores, tiebreak, top_k), scores)

        if cold_ids:
            popularity = model.popularity(candidate_jobs)
            order = self._top_k(popularity, tiebreak, top_k)
            for user_id in cold_ids:
                add(user_id, order, popularity)

        return pd.DataFrame(out, columns=["UserID", "JobID", "score"])

    # ------------------------------------------------------------------ internos
    def _training_interactions(self, data: RunData) -> pd.DataFrame:
        """Candidaturas de treino a vagas visíveis no período de treino."""
        interactions = data.train_interactions[["UserID", "JobID"]].dropna()
        train_jobs = set(data.train_jobs["JobID"].dropna())
        keep = interactions["JobID"].isin(train_jobs)
        if not self.params.get("include_test_user_history", True):
            keep &= interactions["UserID"].isin(set(data.train_users["UserID"].dropna()))
        return interactions[keep].drop_duplicates().reset_index(drop=True)

    @staticmethod
    def _top_k(scores: np.ndarray, tiebreak: np.ndarray, top_k: int) -> np.ndarray:
        """Índices dos k maiores escores, em ordem decrescente e com desempate fixo."""
        keyed = scores + tiebreak
        k = min(top_k, keyed.size)
        if k < keyed.size:
            candidates = np.argpartition(-keyed, k - 1)[:k]
        else:
            candidates = np.arange(keyed.size)
        order = candidates[np.argsort(-keyed[candidates], kind="stable")]
        return order[np.isfinite(keyed[order])]