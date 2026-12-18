# """
# Avaliador de ranking genérico agnóstico ao modelo, compatível com qualquer
# runner que devolva as colunas user_id / job_id / score.

# Métricas computadas por usuário e depois macro-averaged:
#   - Recall@k     — fração dos itens relevantes recuperados no top-k
#   - Precision@k  — fração do top-k que é relevante
#   - NDCG@k       — Normalized Discounted Cumulative Gain com relevância binária
#   - HR@k         — Hit Rate: 1 se ao menos um item relevante está no top-k
#   - MRR@k        — Mean Reciprocal Rank do primeiro acerto dentro do top-k
#   - Accuracy@k   — acurácia de classificação binária sobre o catálogo completo
#                    (requer n_items; inferido de predictions se não fornecido —
#                     veja a nota na docstring de __init__)

# Extensão de ground-truth
# ------------------------
# `RunData.test_interactions` deve conter colunas `UserID` / `JobID`.
# Se estiver vazio ou None, `evaluate()` retorna {} em vez de lançar exceção,
# preservando o fluxo de execução.

# Filtro de usuários
# ------------------
# `only_users_in_both_splits=True` (padrão) avalia apenas usuários presentes em
# ambos train_users e test_interactions. Defina como False para incluir usuários
# "cold-start" que aparecem só no teste (critério original da competição).
# """
# from __future__ import annotations

# import logging
# import math
# from typing import Dict, Iterable, Optional

# import pandas as pd

# from src.data.run_data import RunData
# from src.evaluation.base import BaseEvaluator
# from src.benchmark.registry import EVALUATOR_REGISTRY

# logger = logging.getLogger(__name__)


# @EVALUATOR_REGISTRY.register("ranking_metrics")
# class RankingMetricsEvaluator(BaseEvaluator):
#     """
#     Avaliador de métricas de ranking com suporte a múltiplos cortes @k.

#     Parameters
#     ----------
#     k_values : Iterable[int]
#         Posições de corte avaliadas. Padrão: (5, 10, 20).
#     only_users_in_both_splits : bool
#         Se True (padrão), restringe a avaliação a usuários presentes
#         tanto em train_users quanto em test_interactions.
#     n_items : int | None
#         Tamanho do catálogo de itens. Usado exclusivamente para Accuracy@k.
#         - Se None: inferido via `predictions["JobID"].nunique()`.
#           ⚠️  Atenção: se predictions contém apenas o top-k por usuário
#           (lista truncada), esse valor subestima o catálogo real, tornando
#           o Accuracy@k impreciso. Nesse caso, passe n_items explicitamente.
#         - Se fornecido: usa o valor fixo independentemente das predições.
#     """

#     def __init__(
#         self,
#         k_values: Iterable[int] = (5, 10, 20),
#         only_users_in_both_splits: bool = False,
#         n_items: Optional[int] = None,
#     ) -> None:
#         self.k_values = tuple(k_values)
#         self.only_users_in_both_splits = only_users_in_both_splits
#         self.n_items = n_items

#     # ------------------------------------------------------------------
#     # Helpers de métrica (estáticos, sem estado)
#     # ------------------------------------------------------------------

#     @staticmethod
#     def _recall(hits: int, n_relevant: int) -> float:
#         """Fração dos itens relevantes encontrados no top-k."""
#         return hits / n_relevant if n_relevant > 0 else 0.0

#     @staticmethod
#     def _precision(hits: int, k: int) -> float:
#         """Fração do top-k composta por itens relevantes."""
#         return hits / k if k > 0 else 0.0

#     @staticmethod
#     def _ndcg(top_k: list, true_jobs: set, n_relevant: int, k: int) -> float:
#         """
#         NDCG@k com relevância binária (0/1).

#         DCG  = Σ 1/log2(rank+2)  para cada acerto no top-k
#         IDCG = Σ 1/log2(rank+2)  para min(|relevantes|, k) posições ideais
#         """
#         dcg = sum(
#             1.0 / math.log2(rank + 2)
#             for rank, job_id in enumerate(top_k)
#             if job_id in true_jobs
#         )
#         idcg = sum(
#             1.0 / math.log2(rank + 2)
#             for rank in range(min(n_relevant, k))
#         )
#         return dcg / idcg if idcg > 0 else 0.0

#     @staticmethod
#     def _hit_rate(hits: int) -> float:
#         """1.0 se ao menos um item relevante está no top-k, caso contrário 0.0."""
#         return 1.0 if hits > 0 else 0.0

#     @staticmethod
#     def _mrr(top_k: list, true_jobs: set) -> float:
#         """
#         Reciprocal Rank do primeiro item relevante dentro do top-k.
#         Retorna 0.0 se nenhum item relevante for encontrado no corte.
#         """
#         for rank, job_id in enumerate(top_k):
#             if job_id in true_jobs:
#                 return 1.0 / (rank + 1)
#         return 0.0

#     @staticmethod
#     def _accuracy(hits: int, k: int, n_relevant: int, n_items: int) -> float:
#         """
#         Acurácia de classificação binária sobre o catálogo completo.

#         Interpretação: cada item é classificado como "recomendado" (top-k)
#         ou "não recomendado". Comparando com o ground-truth:
#           TP = acertos no top-k
#           FP = itens no top-k mas irrelevantes       = k - TP
#           FN = itens relevantes fora do top-k        = n_relevant - TP
#           TN = itens irrelevantes fora do top-k      = n_items - k - FN
#           Accuracy = (TP + TN) / n_items

#         Requer n_items > 0 e n_items >= k; caso contrário retorna 0.0.
#         """
#         if n_items <= 0 or n_items < k:
#             return 0.0
#         tp = hits
#         fn = n_relevant - tp
#         tn = max(0, n_items - k - fn)   # max(0,·) protege contra catálogos pequenos
#         return (tp + tn) / n_items

#     # ------------------------------------------------------------------
#     # Ponto de entrada principal
#     # ------------------------------------------------------------------

#     def evaluate(self, predictions: pd.DataFrame, data: RunData) -> Dict[str, float]:
#         """
#         Calcula todas as métricas de ranking e retorna um dict plano.

#         Parameters
#         ----------
#         predictions : pd.DataFrame
#             Colunas obrigatórias: ``user_id``, ``job_id``, ``score``.
#             Pode conter múltiplas linhas por usuário (uma por item candidato).
#         data : RunData
#             Deve ter ``test_interactions`` com colunas ``UserID`` / ``JobID``.

#         Returns
#         -------
#         Dict[str, float]
#             Exemplo de chaves para k_values=(5, 10):
#             ``recall@5``, ``precision@5``, ``ndcg@5``, ``hr@5``,
#             ``mrr@5``, ``accuracy@5``, ``recall@10``, ...
#             Retorna {} se test_interactions estiver vazio ou None.
#         """
#         if data.test_interactions is None or data.test_interactions.empty:
#             logger.warning(
#                 "RankingMetricsEvaluator: `data.test_interactions` está vazio ou None. "
#                 "Retornando {} sem calcular métricas."
#             )
#             return {}

#         # --- ground-truth ------------------------------------------------
#         relevant: Dict = (
#             data.test_interactions
#             .groupby("UserID")["JobID"]
#             .apply(set)
#             .to_dict()
#         )

#         # --- filtro de usuários elegíveis --------------------------------
#         eligible_users = set(relevant)
#         if self.only_users_in_both_splits and data.train_users is not None:
#             eligible_users &= set(data.train_users["UserID"])

#         if not eligible_users:
#             logger.warning(
#                 "RankingMetricsEvaluator: nenhum usuário elegível encontrado "
#                 "após aplicar `only_users_in_both_splits`. Retornando {}."
#             )
#             return {}

#         # --- tamanho do catálogo (para Accuracy@k) -----------------------
#         n_items: int = self.n_items if self.n_items is not None else int(predictions["JobID"].nunique())
#         if self.n_items is None:
#             logger.debug(
#                 "RankingMetricsEvaluator: n_items inferido de predictions = %d. "
#                 "Se predictions é lista truncada, passe n_items explicitamente.",
#                 n_items,
#             )

#         # --- acumuladores ------------------------------------------------
#         per_metric: Dict[str, list] = {}
#         for k in self.k_values:
#             for metric in ("recall", "precision", "ndcg", "hr", "mrr", "accuracy"):
#                 per_metric[f"{metric}@{k}"] = []

#         # --- loop principal ----------------------------------------------
#         for user_id, group in predictions.groupby("UserID"):
#             if user_id not in eligible_users:
#                 continue

#             true_jobs: set = relevant[user_id]
#             n_relevant: int = len(true_jobs)
#             ranked_jobs: list = (
#                 group.sort_values("score", ascending=False)["JobID"].tolist()
#             )

#             for k in self.k_values:
#                 top_k = ranked_jobs[:k]
#                 hits = sum(1 for job_id in top_k if job_id in true_jobs)

#                 per_metric[f"recall@{k}"].append(self._recall(hits, n_relevant))
#                 per_metric[f"precision@{k}"].append(self._precision(hits, k))
#                 per_metric[f"ndcg@{k}"].append(self._ndcg(top_k, true_jobs, n_relevant, k))
#                 per_metric[f"hr@{k}"].append(self._hit_rate(hits))
#                 per_metric[f"mrr@{k}"].append(self._mrr(top_k, true_jobs))
#                 per_metric[f"accuracy@{k}"].append(self._accuracy(hits, k, n_relevant, n_items))

#         return {
#             name: (sum(values) / len(values) if values else 0.0)
#             for name, values in per_metric.items()
#         }

###########################3 Nova implementação
"""
Avaliador de ranking genérico agnóstico ao modelo, compatível com qualquer
runner que devolva as colunas user_id / job_id / score.

Métricas computadas por usuário e depois macro-averaged (média simples entre
usuários, cada usuário pesa igual):
  - Recall@k     — fração dos itens relevantes recuperados no top-k
  - Precision@k  — fração do top-k que é relevante
  - NDCG@k       — Normalized Discounted Cumulative Gain com relevância binária
  - HR@k         — Hit Rate: 1 se ao menos um item relevante está no top-k
  - MRR@k        — Mean Reciprocal Rank do primeiro acerto dentro do top-k
  - Accuracy@k   — acurácia de classificação binária sobre o catálogo completo
                   (tabela de vagas; veja evaluate)

Métrica derivada das médias (NÃO é média por usuário):
  - F1@k         — média harmônica de Precision@k e Recall@k JÁ AGREGADOS:
                   F1@k = 2·P·R / (P + R), com P = precision@k e R = recall@k
                   médios deste fold. Como o evaluator é chamado uma vez por
                   fold, o F1 respeita fold e k automaticamente. Difere da média
                   dos F1 individuais (que tende a ser menor).

Métricas além da acurácia de ranking:
  - Diversity@k  — Intra-List Diversity (ILD): distância cosseno média entre
                   todos os pares de vagas do top-k de cada usuário, depois
                   macro-averaged. Vagas representadas por embeddings de texto
                   (sentence-transformers). Mede diversidade DENTRO da lista.
  - Coverage@k   — cobertura de catálogo: |união dos top-k de todos os usuários
                   avaliados| / tamanho do catálogo (nº de vagas distintas em
                   `jobs`). Métrica GLOBAL (não é média por usuário). Mede
                   diversidade ENTRE usuários.
  - Novelty@k    — novidade por self-information normalizada (0 a 1):
                   -log2(p(i)) / log2(N), onde p(i) é a fração dos usuários de
                   TREINO que interagiram com a vaga i. Média sobre o top-k e
                   depois macro-averaged entre usuários. Quanto maior, menos
                   popular (mais "novo") é o que está sendo recomendado.
                   Requer as interações de treino.

Extensão de ground-truth
------------------------
`RunData.test_interactions` deve conter colunas `UserID` / `JobID`.
Se estiver vazio ou None, `evaluate()` retorna {} em vez de lançar exceção,
preservando o fluxo de execução.

Filtro de usuários
------------------
`only_users_in_both_splits=True` (padrão) avalia apenas usuários presentes em
ambos train_users e test_interactions. Defina como False para incluir usuários
"cold-start" que aparecem só no teste (critério original da competição).
"""
from __future__ import annotations

import html
import logging
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.run_data import RunData
from src.evaluation.base import BaseEvaluator
from src.benchmark.registry import EVALUATOR_REGISTRY

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Cache de modelos no nível do módulo: o evaluator pode ser instanciado uma vez
# por split/modelo e não queremos recarregar os pesos a cada vez.
_EMBEDDER_CACHE: Dict[str, Any] = {}


def _load_embedder(model_name: str) -> Any:
    """Carrega (e memoiza) um SentenceTransformer."""
    if model_name not in _EMBEDDER_CACHE:
        from sentence_transformers import SentenceTransformer  # import tardio

        logger.info("RankingMetricsEvaluator: carregando embedder '%s'.", model_name)
        _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


@EVALUATOR_REGISTRY.register("ranking_metrics")
class RankingMetricsEvaluator(BaseEvaluator):
    """
    Avaliador de métricas de ranking com suporte a múltiplos cortes @k.

    Parameters
    ----------
    k_values : Iterable[int]
        Posições de corte avaliadas. Padrão: (5, 10, 20).
    only_users_in_both_splits : bool
        Se True (padrão), restringe a avaliação a usuários presentes
        tanto em train_users quanto em test_interactions.
    n_items : int
        Mantido por compatibilidade; atualmente NÃO é usado nos cálculos.
        O universo de itens de Accuracy@k e Coverage@k é o catálogo real
        (nº de vagas distintas na tabela de vagas, veja `jobs_attr`).
    compute_diversity : bool
        Se True (padrão), calcula Diversity@k. Se não for possível obter os
        embeddings das vagas (tabela de vagas ausente, sentence-transformers
        não instalado, etc.), a métrica é omitida do resultado (nunca
        preenchida com 0.0) e um warning é emitido.
    embedding_model : str
        Nome do modelo sentence-transformers usado para embutir as vagas.
        Padrão: "paraphrase-multilingual-MiniLM-L12-v2" (multilíngue).
        Alternativa para textos só em inglês: "all-MiniLM-L6-v2".
    job_text_columns : Sequence[str]
        Colunas da tabela de vagas concatenadas (nesta ordem) para formar o
        texto de cada vaga. Colunas ausentes são ignoradas. Os modelos
        truncam a entrada (128 tokens no paraphrase-multilingual, 256 no
        all-MiniLM), por isso o Title vem primeiro.
    jobs_attr : str
        Nome do atributo de `RunData` com a tabela de vagas (DataFrame com
        coluna `JobID` + colunas de texto). Padrão: "jobs".
    item_vectors : Mapping[JobID, np.ndarray] | None
        Vetores de vagas já calculados. Se fornecido, é usado no lugar dos
        embeddings gerados a partir da tabela de vagas.
    embedding_batch_size : int
        Batch size do `encode` do sentence-transformers.
    compute_novelty : bool
        Se True (padrão), calcula Novelty@k. Se as interações de treino não
        estiverem disponíveis, a métrica é omitida (nunca preenchida com 0.0)
        e um warning é emitido.
    train_interactions_attr : str
        Nome do atributo de `RunData` com as interações de treino (DataFrame
        com colunas `UserID` / `JobID`), usadas para estimar a popularidade
        das vagas. Padrão: "train_interactions".
    """

    def __init__(
        self,
        k_values: Iterable[int] = (5, 10, 20),
        only_users_in_both_splits: bool = False,
        n_items: int = 20,
        compute_diversity: bool = True,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        job_text_columns: Sequence[str] = ("Title", "Description", "Requirements"),
        jobs_attr: str = "jobs",
        item_vectors: Optional[Mapping[Any, np.ndarray]] = None,
        embedding_batch_size: int = 64,
        compute_novelty: bool = True,
        train_interactions_attr: str = "train_interactions",
    ) -> None:
        self.k_values = tuple(k_values)
        self.only_users_in_both_splits = only_users_in_both_splits
        self.n_items = n_items
        self.compute_diversity = compute_diversity
        self.embedding_model = embedding_model
        self.job_text_columns = tuple(job_text_columns)
        self.jobs_attr = jobs_attr
        self.item_vectors = item_vectors
        self.embedding_batch_size = embedding_batch_size
        self.compute_novelty = compute_novelty
        self.train_interactions_attr = train_interactions_attr

    # ------------------------------------------------------------------
    # Helpers de métrica (estáticos, sem estado)
    # ------------------------------------------------------------------

    @staticmethod
    def _recall(hits: int, n_relevant: int) -> float:
        """Fração dos itens relevantes encontrados no top-k."""
        return hits / n_relevant if n_relevant > 0 else 0.0

    @staticmethod
    def _precision(hits: int, k: int) -> float:
        """Fração do top-k composta por itens relevantes."""
        return hits / k if k > 0 else 0.0

    @staticmethod
    def _f1(precision: float, recall: float) -> float:
        """
        F1 a partir de Precision e Recall JÁ AGREGADOS (médias entre usuários):

            F1 = 2·P·R / (P + R)        (0.0 se P + R == 0)

        Não é a média dos F1 individuais dos usuários.
        """
        denom = precision + recall
        return 2.0 * precision * recall / denom if denom > 0 else 0.0

    @staticmethod
    def _ndcg(top_k: list, true_jobs: set, n_relevant: int, k: int) -> float:
        """
        NDCG@k com relevância binária (0/1).

        DCG  = Σ 1/log2(rank+2)  para cada acerto no top-k
        IDCG = Σ 1/log2(rank+2)  para min(|relevantes|, k) posições ideais
        """
        dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank, job_id in enumerate(top_k)
            if job_id in true_jobs
        )
        idcg = sum(
            1.0 / math.log2(rank + 2)
            for rank in range(min(n_relevant, k))
        )
        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def _hit_rate(hits: int) -> float:
        """1.0 se ao menos um item relevante está no top-k, caso contrário 0.0."""
        return 1.0 if hits > 0 else 0.0

    @staticmethod
    def _mrr(top_k: list, true_jobs: set) -> float:
        """
        Reciprocal Rank do primeiro item relevante dentro do top-k.
        Retorna 0.0 se nenhum item relevante for encontrado no corte.
        """
        for rank, job_id in enumerate(top_k):
            if job_id in true_jobs:
                return 1.0 / (rank + 1)
        return 0.0

    @staticmethod
    def _accuracy(
        hits: int,
        n_recommended: int,
        n_relevant: int,
        catalog_size: int,
    ) -> float:

        tp = hits
        fp = n_recommended - tp
        fn = n_relevant - tp
        tn = catalog_size - tp - fp - fn

        if catalog_size <= 0 or min(tp, fp, fn, tn) < 0:
            return 0.0

        return (tp + tn) / catalog_size

    @staticmethod
    def _novelty(top_k: list, item_info: Mapping[Any, float]) -> Optional[float]:
        """
        Novelty do top-k: média da self-information normalizada das vagas da lista.

        Vagas sem entrada em `item_info` são ignoradas. Lista vazia → None
        (o usuário não entra na média, em vez de contar como 0.0).
        """
        vals = [item_info[j] for j in top_k if j in item_info]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    @staticmethod
    def _ild(top_k: list, vectors: Mapping[Any, np.ndarray]) -> Optional[float]:
        """
        Intra-List Diversity do top-k: 1 - média da similaridade cosseno entre
        todos os pares (i != j) de vagas da lista.

        Vagas sem vetor são ignoradas. Se restarem menos de 2 vagas, a ILD é
        indefinida e retorna None (o usuário não entra na média, em vez de
        contar como 0.0).
        """
        vecs = [vectors[j] for j in top_k if j in vectors]
        n = len(vecs)
        if n < 2:
            return None
        x = np.vstack(vecs).astype(np.float64)
        x /= np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
        sim = x @ x.T
        mean_off_diag_sim = (sim.sum() - np.trace(sim)) / (n * (n - 1))
        return float(1.0 - mean_off_diag_sim)

    # ------------------------------------------------------------------
    # Popularidade das vagas (usada apenas por Novelty@k)
    # ------------------------------------------------------------------

    def _build_item_novelty(
        self, job_ids: set, data: RunData
    ) -> Optional[Dict[Any, float]]:
        """
        Devolve {JobID: novelty normalizada} para as vagas em job_ids.

        popularity(i) = n_users(i) / N

        novelty(i) = -log2(popularity(i)) / log2(N)

        onde:
            n_users(i) = nº de usuários distintos do treino que interagiram
                        com a vaga i.
            N = nº de usuários distintos nas interações de treino.

        Os valores ficam entre 0 e 1:
            0 = vaga interagida por todos os usuários do treino.
            1 = vaga não vista no treino.

        Vagas sem interações no treino são tratadas como se tivessem
        1 usuário, evitando logaritmo de zero.

        Retorna None se as interações de treino não estiverem disponíveis.
        """
        train = getattr(data, self.train_interactions_attr, None)

        if (
            train is None
            or len(train) == 0
            or not {"UserID", "JobID"} <= set(train.columns)
        ):
            logger.warning(
                "RankingMetricsEvaluator: `data.%s` ausente, vazio ou sem colunas "
                "UserID/JobID. Novelty@k não será calculada.",
                self.train_interactions_attr,
            )
            return None

        n_users = int(train["UserID"].nunique())

        if n_users <= 0:
            return None

        # Com apenas um usuário, não existe intervalo de novidade normalizável.
        if n_users == 1:
            return {j: 0.0 for j in job_ids}

        counts = train.groupby("JobID")["UserID"].nunique()
        max_information = math.log2(n_users)

        info = {
            j: min(
                max(
                    -math.log2(max(int(counts.get(j, 0)), 1) / n_users)
                    / max_information,
                    0.0,
                ),
                1.0,
            )
            for j in job_ids
        }

        n_unseen = sum(1 for j in job_ids if j not in counts.index)

        if job_ids and n_unseen:
            logger.info(
                "RankingMetricsEvaluator: %.1f%% das vagas recomendadas (%d/%d) "
                "não aparecem no treino; novelty delas = 1.0.",
                100.0 * n_unseen / len(job_ids),
                n_unseen,
                len(job_ids),
            )

        return info

    # ------------------------------------------------------------------
    # Embeddings das vagas (usados apenas por Diversity@k)
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(value: Any) -> str:
        """Remove HTML/entidades e normaliza espaços; NaN/None viram ''."""
        try:
            if value is None or pd.isna(value):
                return ""
        except (TypeError, ValueError):
            pass
        text = html.unescape(str(value))
        text = _HTML_TAG_RE.sub(" ", text)
        return _WS_RE.sub(" ", text).strip()

    def _build_item_vectors(
        self, job_ids: set, data: RunData
    ) -> Optional[Dict[Any, np.ndarray]]:
        """
        Devolve {JobID: vetor} apenas para as vagas em `job_ids` (as que de
        fato aparecem em algum top-k), evitando embutir o catálogo inteiro.
        Retorna None se não for possível obter vetores.
        """
        if self.item_vectors is not None:
            return {j: self.item_vectors[j] for j in job_ids if j in self.item_vectors}

        jobs = getattr(data, self.jobs_attr, None)
        if jobs is None or len(jobs) == 0 or "JobID" not in jobs.columns:
            logger.warning(
                "RankingMetricsEvaluator: `data.%s` ausente, vazio ou sem coluna "
                "JobID. Diversity@k não será calculada.",
                self.jobs_attr,
            )
            return None

        cols = [c for c in self.job_text_columns if c in jobs.columns]
        if not cols:
            logger.warning(
                "RankingMetricsEvaluator: nenhuma das colunas de texto %s existe "
                "em `data.%s`. Diversity@k não será calculada.",
                list(self.job_text_columns),
                self.jobs_attr,
            )
            return None

        subset = (
            jobs.loc[jobs["JobID"].isin(job_ids), ["JobID", *cols]]
            .drop_duplicates("JobID")
        )
        ids: List[Any] = []
        texts: List[str] = []
        for job_id, *values in subset.itertuples(index=False, name=None):
            parts = [self._clean_text(v) for v in values]
            text = " . ".join(p for p in parts if p)
            if text:                       # vaga sem nenhum texto não tem embedding útil
                ids.append(job_id)
                texts.append(text)

        if not texts:
            logger.warning(
                "RankingMetricsEvaluator: nenhuma vaga recomendada tem texto "
                "disponível. Diversity@k não será calculada."
            )
            return None

        model = _load_embedder(self.embedding_model)
        embeddings = model.encode(
            texts,
            batch_size=self.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return dict(zip(ids, embeddings))

    # ------------------------------------------------------------------
    # Ponto de entrada principal
    # ------------------------------------------------------------------

    def evaluate(self, predictions: pd.DataFrame, data: RunData) -> Dict[str, float]:
        """
        Calcula todas as métricas de ranking e retorna um dict plano.

        Este método é chamado uma vez por fold/split; todas as médias e o F1
        retornados valem para aquele fold.

        Parameters
        ----------
        predictions : pd.DataFrame
            Colunas obrigatórias: ``UserID``, ``JobID``, ``score``.
            Pode conter múltiplas linhas por usuário (uma por item candidato).
        data : RunData
            Deve ter ``test_interactions`` com colunas ``UserID`` / ``JobID``.
            Deve expor também a tabela de vagas (atributo ``jobs`` por padrão;
            veja ``jobs_attr``) com ``JobID``: o nº de vagas distintas define o
            catálogo usado em Accuracy@k e Coverage@k. Para Diversity@k, essa
            tabela precisa ter também colunas de texto (veja
            ``job_text_columns``).
            Para Novelty@k, deve expor as interações de treino (atributo
            ``train_interactions`` por padrão; veja ``train_interactions_attr``)
            com colunas ``UserID`` / ``JobID``.

        Returns
        -------
        Dict[str, float]
            Exemplo de chaves para k_values=(5, 10):
            ``recall@5``, ``precision@5``, ``ndcg@5``, ``hr@5``, ``mrr@5``,
            ``accuracy@5``, ``f1@5``, ``coverage@5``, ``diversity@5``,
            ``novelty@5``, ``recall@10``, ...
            ``diversity@k`` e ``novelty@k`` só aparecem se os insumos
            (embeddings / interações de treino) puderam ser obtidos.
            Retorna {} se test_interactions estiver vazio ou None.
        """
        if data.test_interactions is None or data.test_interactions.empty:
            logger.warning(
                "RankingMetricsEvaluator: `data.test_interactions` está vazio ou None. "
                "Retornando {} sem calcular métricas."
            )
            return {}

        # --- ground-truth ------------------------------------------------
        relevant: Dict = (
            data.test_interactions
            .groupby("UserID")["JobID"]
            .apply(set)
            .to_dict()
        )

        # --- filtro de usuários elegíveis --------------------------------
        eligible_users = set(relevant)
        if self.only_users_in_both_splits and data.train_users is not None:
            eligible_users &= set(data.train_users["UserID"])

        if not eligible_users:
            logger.warning(
                "RankingMetricsEvaluator: nenhum usuário elegível encontrado "
                "após aplicar `only_users_in_both_splits`. Retornando {}."
            )
            return {}

        # --- universo de itens (Accuracy@k, Coverage@k) ------------------

        jobs = getattr(data, self.jobs_attr, None)

        if jobs is None or jobs.empty or "JobID" not in jobs.columns:
            raise ValueError(
                "Não foi possível calcular as métricas de catálogo: "
                "tabela de vagas ausente, vazia ou sem JobID."
            )

        catalog_size = int(jobs["JobID"].nunique())

        if catalog_size <= 0:
            raise ValueError("O catálogo deve conter ao menos uma vaga.")

        # --- rankings por usuário (passo 1) ------------------------------
        # Só o top-max(k) importa: todas as métricas usam ranked_jobs[:k].
        max_k = max(self.k_values)
        rankings: Dict[Any, list] = {}
        for user_id, group in predictions.groupby("UserID"):
            if user_id not in eligible_users:
                continue
            rankings[user_id] = (
                group.sort_values("score", ascending=False)["JobID"].tolist()[:max_k]
            )

        recommended_jobs: set = set().union(*rankings.values()) if rankings else set()

        # --- vetores das vagas para Diversity@k --------------------------
        vectors: Optional[Mapping[Any, np.ndarray]] = None
        if self.compute_diversity and rankings:
            try:
                vectors = self._build_item_vectors(recommended_jobs, data)
            except Exception:  # noqa: BLE001 — não derrubar o benchmark por causa do embedder
                logger.warning(
                    "RankingMetricsEvaluator: falha ao obter embeddings das vagas. "
                    "Diversity@k não será calculada.",
                    exc_info=True,
                )

        # --- popularidade das vagas para Novelty@k -----------------------
        item_info: Optional[Mapping[Any, float]] = None
        if self.compute_novelty and rankings:
            try:
                item_info = self._build_item_novelty(recommended_jobs, data)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "RankingMetricsEvaluator: falha ao calcular popularidade das "
                    "vagas. Novelty@k não será calculada.",
                    exc_info=True,
                )

        # --- acumuladores (métricas por usuário; F1 sai das médias) ------
        per_metric: Dict[str, list] = {}
        for k in self.k_values:
            for metric in ("recall", "precision", "ndcg", "hr", "mrr", "accuracy"):
                per_metric[f"{metric}@{k}"] = []

        diversity_values: Dict[int, list] = {k: [] for k in self.k_values}
        novelty_values: Dict[int, list] = {k: [] for k in self.k_values}
        covered: Dict[int, set] = {k: set() for k in self.k_values}

        # --- loop principal (passo 2) ------------------------------------
        for user_id, ranked_jobs in rankings.items():
            true_jobs: set = relevant[user_id]
            n_relevant: int = len(true_jobs)

            for k in self.k_values:
                top_k = ranked_jobs[:k]
                hits = sum(1 for job_id in top_k if job_id in true_jobs)

                per_metric[f"recall@{k}"].append(self._recall(hits, n_relevant))
                per_metric[f"precision@{k}"].append(self._precision(hits, k))
                per_metric[f"accuracy@{k}"].append(self._accuracy(hits, len(top_k), n_relevant, catalog_size))
                per_metric[f"ndcg@{k}"].append(self._ndcg(top_k, true_jobs, n_relevant, k))
                per_metric[f"hr@{k}"].append(self._hit_rate(hits))
                per_metric[f"mrr@{k}"].append(self._mrr(top_k, true_jobs))

                covered[k].update(top_k)
                if vectors is not None:
                    ild = self._ild(top_k, vectors)
                    if ild is not None:
                        diversity_values[k].append(ild)
                if item_info is not None:
                    nov = self._novelty(top_k, item_info)
                    if nov is not None:
                        novelty_values[k].append(nov)

        # --- agregação ---------------------------------------------------
        results: Dict[str, float] = {
            name: (sum(values) / len(values) if values else 0.0)
            for name, values in per_metric.items()
        }

        # F1@k a partir de Precision@k e Recall@k médios (deste fold, deste k).
        for k in self.k_values:
            results[f"f1@{k}"] = self._f1(
                results[f"precision@{k}"], results[f"recall@{k}"]
            )

        # Coverage global: união dos top-k / tamanho do catálogo.
        for k in self.k_values:
            results[f"coverage@{k}"] = len(covered[k]) / catalog_size

        # Diversity: só entra se houve ao menos uma lista com ILD definida.
        if vectors is not None:
            for k in self.k_values:
                values = diversity_values[k]
                if values:
                    results[f"diversity@{k}"] = sum(values) / len(values)
                else:
                    logger.warning(
                        "RankingMetricsEvaluator: nenhuma lista com ILD definida "
                        "em k=%d; diversity@%d omitida.", k, k,
                    )

        # Novelty: só entra se a popularidade das vagas pôde ser estimada.
        if item_info is not None:
            for k in self.k_values:
                values = novelty_values[k]
                if values:
                    results[f"novelty@{k}"] = sum(values) / len(values)
                else:
                    logger.warning(
                        "RankingMetricsEvaluator: nenhuma lista com novelty definida "
                        "em k=%d; novelty@%d omitida.", k, k,
                    )

        return results