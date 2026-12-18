import logging
from typing import Any, Dict

import pandas as pd
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.models.LIGHTGCN.lightgcn import LightGCNPyG

logger = logging.getLogger(__name__)


@MODEL_REGISTRY.register("lightgcn")
class LightGCNPyGRunner(BaseRunner):
    """Baseline graph-based: LightGCN do ``torch_geometric`` sobre o grafo
    bipartido usuário-vaga.

    Independente do runner e do modelo do LightGCN próprio. Diferente do
    UserKNN, não consome vetores de representação: aprende embeddings de ID
    a partir da estrutura do grafo de ``train_interactions``.
    """

    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self.model: LightGCNPyG | None = None

    def fit(self, data, output_dir) -> None:
        self.model = LightGCNPyG(
            interaction_user_col=self.params.get("interaction_user_col", "UserID"),
            interaction_item_col=self.params.get("interaction_item_col", "JobID"),
            embedding_dim=self.params.get("embedding_dim", 64),
            n_layers=self.params.get("n_layers", 2),
            learning_rate=self.params.get("learning_rate", 1e-3),
            reg_weight=self.params.get("reg_weight", 1e-4),
            batch_size=self.params.get("batch_size", 2048),
            epochs=self.params.get("epochs", 200),
            embedding_init=self.params.get("embedding_init", "normal"),
            exclude_seen=self.params.get("exclude_seen", True),
            cold_start=self.params.get("cold_start", "none"),
            seed=self.params.get("seed", 2020),
            device=self.params.get("device"),
            predict_batch_size=self.params.get("predict_batch_size", 256),
            log_every=self.params.get("log_every", 0),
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
                "LightGCNPyG: %d de %d usuários ficaram sem recomendações "
                "(sem interações de treino no grafo).",
                n_without_recs,
                len(user_ids),
            )

        rows = [
            {"UserID": user_id, "JobID": job_id, "score": score}
            for user_id in user_ids
            for job_id, score in recommendations[user_id]
        ]
        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])