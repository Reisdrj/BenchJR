from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.models.KNN.user_knn import UserKNN


def _to_id_vectors(ids, matrix) -> dict[Any, np.ndarray]:
    """Converte uma matriz de vetores em {ID: vetor}."""
    ids = list(ids)

    if len(ids) != matrix.shape[0]:
        raise ValueError(
            f"Há {len(ids)} IDs, mas a matriz tem {matrix.shape[0]} linhas."
        )

    result = {}
    for row_index, entity_id in enumerate(ids):
        if pd.isna(entity_id):
            continue
        if entity_id in result:
            raise ValueError(f"ID duplicado: {entity_id!r}")
        result[entity_id] = np.asarray(matrix[row_index]).ravel().astype(
            np.float32, copy=False
        )
    return result


@lru_cache(maxsize=2)
def _load_encoder(model_name: str):
    # Cache em nível de módulo: o runner é instanciado a cada janela, e sem
    # isso o modelo seria recarregado do disco em toda janela.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def generate_embeddings(
    run_data,
    model_name: str = "all-MiniLM-L6-v2",
) -> dict[str, dict[Any, np.ndarray]]:
    """Embeddings semânticos dos currículos (train_users e test_users).

    O modelo é pré-treinado e fixo: codificar os usuários de teste não ajusta
    nada com dados ou rótulos do teste. As vagas não são codificadas, porque
    o UserKNN só usa vetores de usuários.
    """
    model = _load_encoder(model_name)

    train_user_vectors = model.encode(
        run_data.train_users["Description"].fillna("").tolist(),
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    test_user_vectors = model.encode(
        run_data.test_users["Description"].fillna("").tolist(),
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    train_users_by_id = _to_id_vectors(
        run_data.train_users["UserID"], train_user_vectors
    )
    test_users_by_id = _to_id_vectors(
        run_data.test_users["UserID"], test_user_vectors
    )

    return {
        "train_users": train_users_by_id,
        "test_users": test_users_by_id,
        "users": {**train_users_by_id, **test_users_by_id},
    }


@MODEL_REGISTRY.register("userknn")
class UserKNNRunner(BaseRunner):
    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self.model: UserKNN | None = None
        # Se vier pronto no config/código, tem prioridade sobre a geração.
        self._representations: dict[Any, np.ndarray] | None = params.get(
            "representations"
        )

    def _build_representations(self, data) -> dict[Any, np.ndarray]:
        model_name = self.params.get("embedding_model", "all-MiniLM-L6-v2")
        # "users" = train_users + test_users: o recommend busca o vetor do
        # usuário-alvo (teste) pelo mesmo provider dos vizinhos (treino).
        return generate_embeddings(data, model_name)["users"]

    def fit(self, data, output_dir) -> None:
        if self._representations is None:
            self._representations = self._build_representations(data)

        self.model = UserKNN(
            user_id_col=self.params.get("user_id_col", "UserID"),
            interaction_user_col=self.params.get(
                "interaction_user_col", "UserID"
            ),
            interaction_item_col=self.params.get(
                "interaction_item_col", "JobID"
            ),
            k_neighbors=self.params.get("k_neighbors", 20),
            metric=self.params.get("metric", "cosine"),
            interaction_value_col=self.params.get("interaction_value_col"),
            exclude_seen=self.params.get("exclude_seen", True),
            representations=self._representations,
        )
        self.model.fit(data)

    def predict(self, data, output_dir) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        user_col = self.params.get("interaction_user_col", "UserID")
        item_col = self.params.get("item_id_col", "JobID")
        n_recommendations = self.params.get("n_recommendations", 20)

        interactions = getattr(data, "test_interactions", None)
        if interactions is None:
            interactions = data.train_interactions

        user_ids = interactions[user_col].dropna().drop_duplicates().tolist()
        candidate_items = data.jobs[item_col].dropna().drop_duplicates().tolist()

        rows = []
        for user_id in user_ids:
            recommendations = self.model.recommend(
                user_id=user_id,
                n_recommendations=n_recommendations,
                candidate_items=candidate_items,
            )
            rows.extend(
                {"UserID": user_id, "JobID": job_id, "score": score}
                for job_id, score in recommendations
            )

        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])