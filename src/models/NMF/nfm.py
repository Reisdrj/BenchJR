"""Baseline de filtragem colaborativa por fatoração de matrizes não negativas (NMF).

A matriz usuário × vaga é binária (1 = candidatura observada) e esparsa. A
fatoração ``X ≈ W·H`` usa ``sklearn.decomposition.NMF``; o escore de um par é
``W[u]·H[:, j]``. Como todo baseline puramente colaborativo, o modelo só conhece
usuários e vagas presentes nas interações de treino: o runner decide o que fazer
com usuários e vagas sem fatores (cold-start).

Observação: no NMF clássico os pares não observados entram como zero (e não como
dados ausentes). É o comportamento esperado de um baseline simples para
feedback implícito.
"""

from __future__ import annotations

import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF


class NMFRecommender:
    """NMF sobre a matriz binária usuário × vaga, com popularidade como apoio."""

    def __init__(
        self,
        n_components: int = 128,
        init: str = "nndsvda",
        solver: str = "cd",
        beta_loss: str = "frobenius",
        alpha_W: float = 0.01,
        alpha_H: float | str = "same",
        l1_ratio: float = 0.0,
        max_iter: int = 500,
        tol: float = 1e-4,
        random_state: int = 0,
    ) -> None:
        if n_components <= 0:
            raise ValueError("n_components deve ser maior que zero.")
        if max_iter <= 0:
            raise ValueError("max_iter deve ser maior que zero.")
        if beta_loss != "frobenius" and solver != "mu":
            raise ValueError("beta_loss diferente de 'frobenius' exige solver='mu'.")

        self.n_components = n_components
        self.init = init
        self.solver = solver
        self.beta_loss = beta_loss
        self.alpha_W = alpha_W
        self.alpha_H = alpha_H
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self._fitted = False

    # ------------------------------------------------------------------ treino
    def fit(self, interactions: pd.DataFrame) -> NMFRecommender:
        """Ajusta o NMF a partir de um DataFrame com as colunas UserID e JobID."""
        pairs = (
            interactions[["UserID", "JobID"]].dropna().drop_duplicates().reset_index(drop=True)
        )
        if pairs.empty:
            raise ValueError("Não há interações para ajustar o NMF.")

        user_codes, user_uniques = pd.factorize(pairs["UserID"])
        job_codes, job_uniques = pd.factorize(pairs["JobID"])
        n_users, n_jobs = len(user_uniques), len(job_uniques)

        matrix = sparse.csr_matrix(
            (np.ones(len(pairs), dtype=np.float64), (user_codes, job_codes)),
            shape=(n_users, n_jobs),
        )

        n_components = min(self.n_components, n_users, n_jobs)
        if n_components < self.n_components:
            warnings.warn(
                f"n_components reduzido de {self.n_components} para {n_components} "
                f"(matriz {n_users}×{n_jobs}).",
                stacklevel=2,
            )

        model = NMF(
            n_components=n_components,
            init=self.init,
            solver=self.solver,
            beta_loss=self.beta_loss,
            alpha_W=self.alpha_W,
            alpha_H=self.alpha_H,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
        )
        self.W_ = model.fit_transform(matrix)
        self.H_ = model.components_
        self.n_iter_ = int(model.n_iter_)
        self.reconstruction_err_ = float(model.reconstruction_err_)
        self.converged_ = self.n_iter_ < self.max_iter

        self.n_components_ = n_components
        self.X_ = matrix
        self.user_ids_ = list(user_uniques)
        self.job_ids_ = list(job_uniques)
        self.user_index_ = {user_id: i for i, user_id in enumerate(self.user_ids_)}
        self.job_index_ = {job_id: i for i, job_id in enumerate(self.job_ids_)}
        # Fração dos usuários de treino que se candidatou a cada vaga.
        self.popularity_ = np.asarray(matrix.sum(axis=0)).ravel() / n_users
        self._fitted = True
        return self

    # ---------------------------------------------------------------- consulta
    def knows_user(self, user_id: Any) -> bool:
        self._check_fitted()
        return user_id in self.user_index_

    def known_job_mask(self, job_ids: Iterable[Any]) -> np.ndarray:
        """Máscara booleana: a vaga tem fatores (apareceu no treino)?"""
        self._check_fitted()
        return np.fromiter(
            (job_id in self.job_index_ for job_id in job_ids), dtype=bool
        )

    def user_factors(self, user_ids: Iterable[Any]) -> np.ndarray:
        """Matriz (n_usuários, k) de fatores. Lança KeyError para usuário desconhecido."""
        self._check_fitted()
        rows = [self.user_index_[user_id] for user_id in user_ids]
        return self.W_[rows]

    def job_factors(self, job_ids: Iterable[Any]) -> np.ndarray:
        """Matriz (k, n_vagas); vagas desconhecidas ficam com coluna de zeros."""
        self._check_fitted()
        job_ids = list(job_ids)
        factors = np.zeros((self.n_components_, len(job_ids)), dtype=np.float64)
        for position, job_id in enumerate(job_ids):
            index = self.job_index_.get(job_id)
            if index is not None:
                factors[:, position] = self.H_[:, index]
        return factors

    def popularity(self, job_ids: Iterable[Any]) -> np.ndarray:
        """Popularidade de treino de cada vaga (0 para vagas desconhecidas)."""
        self._check_fitted()
        return np.array(
            [
                self.popularity_[self.job_index_[job_id]] if job_id in self.job_index_ else 0.0
                for job_id in job_ids
            ],
            dtype=np.float64,
        )

    def seen_jobs(self, user_id: Any) -> list[Any]:
        """Vagas a que o usuário se candidatou no treino."""
        self._check_fitted()
        row = self.X_.getrow(self.user_index_[user_id])
        return [self.job_ids_[int(index)] for index in row.indices]

    def score(self, user_ids: Iterable[Any], job_ids: Iterable[Any]) -> np.ndarray:
        """Escores W·H para todos os pares (usuários conhecidos × vagas)."""
        return self.user_factors(user_ids) @ self.job_factors(job_ids)

    # --------------------------------------------------------------- internos
    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("O modelo ainda não foi ajustado; chame fit().")