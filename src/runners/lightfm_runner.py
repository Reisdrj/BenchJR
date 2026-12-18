import logging
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.models.LIGHTFM.lightfm import LightFMRecommender
import torch

logger = logging.getLogger(__name__)

_DEFAULT_ITEM_TEXT_COLS = ("Title", "Description", "Requirements")


@lru_cache(maxsize=2)
def _load_encoder(model_name: str):
    # Cache em nível de módulo: o runner é instanciado a cada janela, e sem
    # isso o modelo seria recarregado do disco em toda janela.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@MODEL_REGISTRY.register("lightfm")
class LightFMRunner(BaseRunner):
    """Baseline híbrido: LightFM (biblioteca ``lightfm``) com features de conteúdo.

    Por padrão usa identidade + conteúdo (currículo do usuário e texto da vaga,
    codificados com SentenceTransformer, como no UserKNNRunner), o que permite
    pontuar usuários de teste sem histórico e vagas sem interação de treino.
    Com ``use_user_features=False`` e ``use_item_features=False`` vira uma
    fatoração colaborativa pura (WARP/BPR).

    Os vetores de conteúdo são reduzidos por PCA (``user_components`` e
    ``item_components``, padrão 64) porque o custo de treino do LightFM cresce
    com o número de features ativas; use ``None`` para a dimensão completa.
    """

    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self.model: LightFMRecommender | None = None

    # ------------------------------------------------------ representações

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        model_name = self.params.get("embedding_model", "all-MiniLM-L6-v2")
        return _load_encoder(model_name).encode(
            texts, show_progress_bar=False, convert_to_numpy=True
        )

    def _user_representations(self, data) -> dict[Any, np.ndarray]:
        id_col = self.params.get("user_id_col", "UserID")
        text_col = self.params.get("user_text_col", "Description")
        frames = [
            frame
            for frame in (getattr(data, "train_users", None), getattr(data, "test_users", None))
            if frame is not None
        ]
        users = pd.concat(frames).dropna(subset=[id_col]).drop_duplicates(subset=[id_col])
        if text_col not in users.columns:
            raise ValueError(f"users não tem a coluna de texto {text_col!r} (user_text_col)")
        vectors = self._encode_texts(users[text_col].fillna("").astype(str).tolist())
        return {uid: np.asarray(vec, dtype=np.float32) for uid, vec in zip(users[id_col], vectors)}

    def _item_representations(self, data) -> dict[Any, np.ndarray]:
        id_col = self.params.get("item_id_col", "JobID")
        # ``train_jobs`` (se o RunData expuser) cobre vagas do treino que já
        # não estão em ``jobs``; sem ela, essas vagas ficam sem conteúdo.
        frames = [
            frame
            for frame in (getattr(data, "train_jobs", None), getattr(data, "jobs", None))
            if frame is not None
        ]
        jobs = pd.concat(frames).dropna(subset=[id_col]).drop_duplicates(subset=[id_col])

        text_cols = self.params.get("item_text_cols")
        if text_cols is None:
            text_cols = [c for c in _DEFAULT_ITEM_TEXT_COLS if c in jobs.columns]
        missing = [c for c in text_cols if c not in jobs.columns]
        if not text_cols or missing:
            raise ValueError(
                f"jobs sem colunas de texto utilizáveis (item_text_cols={text_cols}, "
                f"ausentes={missing}, disponíveis={list(jobs.columns)})"
            )
        logger.info("LightFM: texto das vagas = %s", text_cols)
        texts = jobs[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
        vectors = self._encode_texts(texts)
        return {jid: np.asarray(vec, dtype=np.float32) for jid, vec in zip(jobs[id_col], vectors)}

    # ------------------------------------------------------------- fit/predict

    def fit(self, data, output_dir) -> None:
        user_reps = self.params.get("user_representations")
        if user_reps is None and self.params.get("use_user_features", True):
            user_reps = self._user_representations(data)
        item_reps = self.params.get("item_representations")
        if item_reps is None and self.params.get("use_item_features", True):
            item_reps = self._item_representations(data)

        self.model = LightFMRecommender(
            interaction_user_col=self.params.get("interaction_user_col", "UserID"),
            interaction_item_col=self.params.get("interaction_item_col", "JobID"),
            user_representations=user_reps,
            item_representations=item_reps,
            user_identity=self.params.get("user_identity", True),
            item_identity=self.params.get("item_identity", True),
            normalize_features=self.params.get("normalize_features", True),
            user_components=self.params.get("user_components", 64),
            item_components=self.params.get("item_components", 64),
            no_components=self.params.get("no_components", 64),
            loss=self.params.get("loss", "warp"),
            learning_rate=self.params.get("learning_rate", 0.05),
            learning_schedule=self.params.get("learning_schedule", "adagrad"),
            max_sampled=self.params.get("max_sampled", 10),
            user_alpha=self.params.get("user_alpha", 0.0),
            item_alpha=self.params.get("item_alpha", 0.0),
            epochs=self.params.get("epochs", 30),
            num_threads=self.params.get("num_threads", 1),
            exclude_seen=self.params.get("exclude_seen", True),
            cold_start=self.params.get("cold_start", "none"),
            seed=self.params.get("seed", 2020),
            predict_batch_size=self.params.get("predict_batch_size", 256),
        )
        self.model.fit(data)

    def predict(self, data, output_dir) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        user_col = self.params.get("interaction_user_col", "UserID")
        item_col = self.params.get("item_id_col", "JobID")
        n_recommendations = self.params.get("n_recommendations", 20)

        # Mesma escolha de usuários do UserKNNRunner, para os resultados
        # serem comparáveis. Só a lista de usuários é lida daqui.
        interactions = getattr(data, "test_interactions", None)
        if interactions is None:
            interactions = data.train_interactions

        user_ids = interactions[user_col].dropna().drop_duplicates().tolist()
        candidate_items = data.jobs[item_col].dropna().drop_duplicates().tolist()

        recommendations = self.model.recommend_many(
            user_ids,
            n_recommendations=n_recommendations,
            candidate_items=candidate_items,
        )

        n_without_recs = sum(1 for recs in recommendations.values() if not recs)
        if n_without_recs:
            logger.warning(
                "LightFM: %d de %d usuários ficaram sem recomendações "
                "(sem identidade de treino nem vetor de conteúdo).",
                n_without_recs,
                len(user_ids),
            )

        rows = [
            {"UserID": user_id, "JobID": job_id, "score": score}
            for user_id in user_ids
            for job_id, score in recommendations[user_id]
        ]
        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])