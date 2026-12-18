from typing import Any, Dict

import numpy as np
import pandas as pd
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.models.KNN.item_knn import ItemKNN


def _to_id_vectors(ids, vectors) -> dict[Any, np.ndarray]:
    # Se você já tem _to_id_vectors em outro módulo, importe-o no lugar desta.
    return {id_: vec for id_, vec in zip(list(ids), vectors)}


@MODEL_REGISTRY.register("itemknn")
class ItemKNNRunner(BaseRunner):
    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self.model: ItemKNN | None = None
        self._representations: dict[Any, np.ndarray] | None = params.get(
            "representations"
        )

    def _build_representations(self, data) -> dict[Any, np.ndarray]:
        """Gera embeddings dos jobs com um SentenceTransformer pré-treinado."""
        from sentence_transformers import SentenceTransformer

        item_col = self.params.get("item_id_col", "JobID")
        text_col = self.params.get("embedding_text_col", "Description")
        model_name = self.params.get("embedding_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

        model = SentenceTransformer(model_name, device="cuda")

        # O ItemKNN usa interações de treino, então precisa de vetores tanto
        # para os jobs do treino quanto para o catálogo de avaliação.
        # O modelo é pré-treinado e fixo: codificar os dois catálogos não
        # ajusta nada com dados ou rótulos do teste.
        catalogs = [data.jobs]
        train_jobs = getattr(data, "train_jobs", None)
        if train_jobs is not None:
            catalogs.insert(0, train_jobs)

        all_jobs = (
            pd.concat(catalogs, ignore_index=True)
            .dropna(subset=[item_col])
            .drop_duplicates(item_col, keep="last")
            .reset_index(drop=True)
        )

        item_vectors = model.encode(
            all_jobs[text_col].fillna("").tolist(),
            batch_size=self.params.get("embedding_batch_size", 64),
            show_progress_bar=self.params.get("show_progress_bar", True),
            convert_to_numpy=True,
        )

        return _to_id_vectors(all_jobs[item_col], item_vectors)

    def fit(self, data, output_dir) -> None:
        jobs = data.jobs
        item_col = self.params.get("item_id_col", "JobID")
        candidate_items = jobs[item_col].dropna().drop_duplicates().tolist()

        if self._representations is None:
            self._representations = self._build_representations(data)

        self.model = ItemKNN(
            item_id_col=item_col,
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
            similarity_batch_size=self.params.get(
                "similarity_batch_size", 128
            ),
            representations=self._representations,
        )

        # Restringe os vizinhos recomendáveis ao catálogo desta execução.
        self.model.fit(data, candidate_items=candidate_items)

    def predict(self, data, output_dir) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        user_col = self.params.get("interaction_user_col", "UserID")
        item_col = self.params.get("item_id_col", "JobID")
        n_recommendations = self.params.get("n_recommendations", 20)
        interactions = getattr(data, "test_interactions", None)

        user_ids = interactions[user_col].dropna().drop_duplicates().tolist()
        candidate_items = (
            data.jobs[item_col].dropna().drop_duplicates().tolist()
        )

        rows = []
        for user_id in user_ids:
            recommendations = self.model.recommend(
                user_id=user_id,
                n_recommendations=n_recommendations,
                candidate_items=candidate_items,
            )
            rows.extend(
                {
                    "UserID": user_id,
                    "JobID": job_id,
                    "score": score,
                }
                for job_id, score in recommendations
            )

        # Mesmo contrato dos outros runners e do RankingMetricsEvaluator.
        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])