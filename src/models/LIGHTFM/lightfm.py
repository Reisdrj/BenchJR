"""LightFM (Kula, 2015) como recomendador híbrido sobre a biblioteca ``lightfm``.

O modelo usa a implementação existente (``lightfm.LightFM``) para treinar e
mantém o mesmo contrato do ``UserKNN``/``LightGCN`` do benchmark: o argumento
``run_data`` de ``fit`` é duck-typed e só ``train_interactions`` é lido (as
interações de teste nunca são tocadas); nomes de coluna seguem o padrão
(``UserID`` / ``JobID``).

Como o LightFM representa cada usuário e cada item
-------------------------------------------------
A representação de uma entidade é a SOMA dos embeddings das suas features, e o
score é ``u . i + b_u + b_i``. Aqui cada entidade pode ter dois tipos de feature:

* **identidade** (uma feature indicadora por usuário/item visto no treino):
  é o que torna o modelo uma fatoração de matrizes colaborativa;
* **conteúdo** (vetores fornecidos por quem chama, como o ``representations``
  do ``UserKNN``): cada dimensão do vetor vira uma coluna de feature. Isso
  permite pontuar usuários e vagas SEM interação de treino, usando só o
  conteúdo (a vantagem do LightFM sobre o LightGCN).

Sem vetores de conteúdo o modelo é uma fatoração colaborativa pura (WARP/BPR);
nesse caso usuários e vagas fora do treino não podem ser pontuados.

Exemplo::

    recommender = LightFMRecommender(
        user_representations=user_vectors,   # {UserID: vetor}, opcional
        item_representations=job_vectors,    # {JobID: vetor}, opcional
        no_components=64,
        loss="warp",
        epochs=30,
    ).fit(run_data)

    recs = recommender.recommend_many(
        user_ids, n_recommendations=20, candidate_items=run_data.jobs["JobID"]
    )

Instalação: ``pip install lightfm`` (Python <= 3.11) ou ``pip install
lightfm-next`` (fork compatível com Python 3.12+; mesmo ``import lightfm``).
Não instale os dois ao mesmo tempo.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"[DPGNN] Device selecionado: {DEVICE}")

try:
    from lightfm import LightFM
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Requer a biblioteca lightfm: pip install lightfm (Python <= 3.11) "
        "ou pip install lightfm-next (Python 3.12+)"
    ) from exc

logger = logging.getLogger(__name__)

Loss = Literal["warp", "bpr", "logistic", "warp-kos"]
ColdStart = Literal["none", "popularity"]

_ITEM_CHUNK = 20_000  # itens convertidos em features por vez (limita memória)


class _EntityFeatures:
    """Monta a matriz de features (identidade + conteúdo) de usuários OU itens."""

    def __init__(
        self,
        name: str,
        representations: Optional[dict[Any, np.ndarray]],
        use_identity: bool,
        normalize: bool,
        n_components: Optional[int],
    ) -> None:
        self.name = name
        self.representations = representations
        self.use_identity = use_identity
        self.normalize = normalize
        self.n_components = n_components

        self.id_to_idx: dict[Any, int] = {}
        self.n_identity = 0
        self.dim = 0  # colunas de conteúdo (depois da projeção, se houver)
        self._raw_dim = 0
        self._mean: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None

    @property
    def n_features(self) -> int:
        return self.n_identity + self.dim

    @property
    def has_content(self) -> bool:
        return self.dim > 0

    def fit(self, warm_ids: list[Any], id_to_idx: dict[Any, int]) -> None:
        """Define as colunas a partir das entidades vistas no treino."""
        self.id_to_idx = id_to_idx
        self.n_identity = len(warm_ids) if self.use_identity else 0

        if self.representations is not None:
            present = [i for i in warm_ids if i in self.representations]
            if not present:
                raise ValueError(
                    f"Nenhum {self.name} do treino tem vetor em {self.name}_representations; "
                    "confira se os IDs (tipo e valores) coincidem com train_interactions"
                )
            vectors, expected = [], None
            for entity_id in present:
                vector = self._validate(entity_id, expected)
                expected = vector.size  # o primeiro vetor define a dimensão
                vectors.append(vector)
            raw = np.vstack(vectors)
            self._raw_dim = raw.shape[1]
            self.dim = self._raw_dim
            if self.n_components is not None:
                if not 0 < self.n_components <= min(raw.shape):
                    raise ValueError(
                        f"{self.name}_components deve estar em (0, {min(raw.shape)}]"
                    )
                # Projeção PCA ajustada SÓ nas entidades de treino (sem teste).
                self._mean = raw.mean(axis=0, dtype=np.float64)
                centered = raw.astype(np.float64) - self._mean
                eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
                top = np.argsort(eigenvalues)[::-1][: self.n_components]
                self._components = eigenvectors[:, top].T.astype(np.float32)
                self.dim = self.n_components

        if self.n_features == 0:
            raise ValueError(
                f"{self.name}: sem features (identidade desligada e sem representações)"
            )

    def is_scorable(self, entity_id: Any) -> bool:
        """Tem identidade treinada ou vetor de conteúdo?"""
        if self.use_identity and entity_id in self.id_to_idx:
            return True
        return self.representations is not None and entity_id in self.representations

    def matrix(self, ids: list[Any]) -> sp.csr_matrix:
        """Matriz CSR (len(ids) x n_features). Linhas sem sinal ficam zeradas."""
        n = len(ids)
        blocks: list[sp.spmatrix] = []
        if self.n_identity:
            idx = np.fromiter((self.id_to_idx.get(i, -1) for i in ids), dtype=np.int64, count=n)
            rows = np.flatnonzero(idx >= 0)
            blocks.append(
                sp.csr_matrix(
                    (np.ones(rows.size, dtype=np.float32), (rows, idx[rows])),
                    shape=(n, self.n_identity),
                )
            )
        if self.has_content:
            assert self.representations is not None
            present = [k for k, i in enumerate(ids) if i in self.representations]
            content = np.zeros((n, self.dim), dtype=np.float32)
            if present:
                raw = np.vstack(
                    [self._validate(ids[k], expected=self._raw_dim) for k in present]
                )
                content[present] = self._prepare(raw)
            blocks.append(sp.csr_matrix(content))
        return sp.hstack(blocks, format="csr", dtype=np.float32)

    def _prepare(self, raw: np.ndarray) -> np.ndarray:
        x = raw.astype(np.float32, copy=False)
        if self._components is not None:
            x = (x - self._mean.astype(np.float32)) @ self._components.T
        if self.normalize:
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            x = x / np.where(norms > 0, norms, 1.0)
        return x.astype(np.float32, copy=False)

    def _validate(self, entity_id: Any, expected: Optional[int]) -> np.ndarray:
        assert self.representations is not None
        vector = np.asarray(self.representations[entity_id], dtype=float)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(
                f"Vector for {self.name} {entity_id!r} must be a non-empty 1D vector"
            )
        if not np.isfinite(vector).all():
            raise ValueError(f"Vector for {self.name} {entity_id!r} contains non-finite values")
        if expected is not None and vector.size != expected:
            raise ValueError(
                f"Vector for {self.name} {entity_id!r} has size {vector.size}; expected {expected}"
            )
        return vector


class LightFMRecommender:
    """Recomenda itens pontuados por um ``lightfm.LightFM`` treinado.

    Args:
        interaction_user_col: Coluna de usuário em ``train_interactions``.
        interaction_item_col: Coluna de item em ``train_interactions``.
        user_representations: ``{UserID: vetor}`` de conteúdo (opcional). Pode
            incluir usuários de teste: eles são pontuados só pelo conteúdo.
        item_representations: ``{JobID: vetor}`` de conteúdo (opcional). Vagas
            sem interação de treino podem ser pontuadas pelo conteúdo.
        user_identity / item_identity: Se há uma feature indicadora por
            usuário/item de treino. Com ``False`` todo o sinal passa pelo
            conteúdo e usuários/itens novos ficam consistentes com os de treino.
        normalize_features: Normaliza L2 cada vetor de conteúdo (mesma escala
            da feature de identidade, que vale 1).
        user_components / item_components: Se informado, reduz os vetores de
            conteúdo a esse número de dimensões (PCA ajustado só no treino).
            O custo de cada atualização do LightFM cresce com o número de
            features ativas, então vetores densos grandes deixam o treino lento.
        no_components: Dimensão dos embeddings latentes.
        loss: ``"warp"`` (otimiza o topo do ranking, padrão), ``"bpr"``
            (otimiza AUC) ou ``"warp-kos"``. ``"logistic"`` só faz sentido com
            feedback negativo explícito; com interações apenas positivas, como
            aqui, ele não aprende a ranquear (verificado em dados sintéticos).
        learning_rate, learning_schedule, max_sampled, user_alpha, item_alpha:
            Hiperparâmetros do ``LightFM`` (``alpha`` é a regularização L2).
        epochs: Épocas de treino. Fixo, sem validação: calibre com parte do
            treino, nunca com o teste.
        num_threads: Threads do LightFM. Com mais de 1, o treino é paralelo
            (hogwild) e deixa de ser exatamente reprodutível.
        exclude_seen: Exclui itens das interações de treino do usuário-alvo.
        cold_start: Usuários sem identidade nem vetor: ``"none"`` devolve
            ``[]``; ``"popularity"`` usa popularidade (NÃO é LightFM).
        seed: Semente do LightFM (inicialização e amostragem de negativos).
        predict_batch_size: Usuários pontuados por produto de matrizes.
    """

    def __init__(
        self,
        interaction_user_col: str = "UserID",
        interaction_item_col: str = "JobID",
        user_representations: Optional[dict[Any, np.ndarray]] = None,
        item_representations: Optional[dict[Any, np.ndarray]] = None,
        user_identity: bool = True,
        item_identity: bool = True,
        normalize_features: bool = True,
        user_components: Optional[int] = None,
        item_components: Optional[int] = None,
        no_components: int = 64,
        loss: Loss = "warp",
        learning_rate: float = 0.05,
        learning_schedule: str = "adagrad",
        max_sampled: int = 10,
        user_alpha: float = 0.0,
        item_alpha: float = 0.0,
        epochs: int = 30,
        num_threads: int = 1,
        exclude_seen: bool = True,
        cold_start: ColdStart = "none",
        seed: int = 2020,
        predict_batch_size: int = 256,
    ) -> None:
        if no_components <= 0:
            raise ValueError("no_components must be greater than zero")
        if epochs < 0:
            raise ValueError("epochs cannot be negative")
        if num_threads < 1:
            raise ValueError("num_threads must be 1 or larger")
        if predict_batch_size <= 0:
            raise ValueError("predict_batch_size must be greater than zero")
        if loss not in ("warp", "bpr", "logistic", "warp-kos"):
            raise ValueError("loss must be 'warp', 'bpr', 'logistic' or 'warp-kos'")
        if cold_start not in ("none", "popularity"):
            raise ValueError("cold_start must be 'none' or 'popularity'")

        self.interaction_user_col = interaction_user_col
        self.interaction_item_col = interaction_item_col
        self.user_representations = user_representations
        self.item_representations = item_representations
        self.user_identity = user_identity
        self.item_identity = item_identity
        self.normalize_features = normalize_features
        self.user_components = user_components
        self.item_components = item_components
        self.no_components = no_components
        self.loss = loss
        self.learning_rate = learning_rate
        self.learning_schedule = learning_schedule
        self.max_sampled = max_sampled
        self.user_alpha = user_alpha
        self.item_alpha = item_alpha
        self.epochs = epochs
        self.num_threads = num_threads
        self.exclude_seen = exclude_seen
        self.cold_start = cold_start
        self.seed = seed
        self.predict_batch_size = predict_batch_size

        self._user_ids: list[Any] = []
        self._item_ids: list[Any] = []
        self._user_to_idx: dict[Any, int] = {}
        self._item_to_idx: dict[Any, int] = {}
        self._indptr: Optional[np.ndarray] = None
        self._indices: Optional[np.ndarray] = None
        self._item_degree: Optional[np.ndarray] = None
        self._users: Optional[_EntityFeatures] = None
        self._items: Optional[_EntityFeatures] = None
        self.model: Optional[LightFM] = None
        self._fitted = False

    # ------------------------------------------------------------------ fit

    def fit(self, run_data: Any) -> LightFMRecommender:
        """Treina o LightFM com as interações de treino (e features, se houver)."""
        interactions = run_data.train_interactions
        self._require_columns(
            interactions,
            [self.interaction_user_col, self.interaction_item_col],
            "train_interactions",
        )

        # Grafo binário: linhas repetidas usuário-item viram uma só interação.
        pairs = (
            interactions[[self.interaction_user_col, self.interaction_item_col]]
            .dropna()
            .drop_duplicates()
        )
        if pairs.empty:
            raise ValueError("train_interactions has no usable (user, item) rows")

        user_codes, self._user_ids = self._factorize(pairs[self.interaction_user_col])
        item_codes, self._item_ids = self._factorize(pairs[self.interaction_item_col])
        self._user_to_idx = {uid: i for i, uid in enumerate(self._user_ids)}
        self._item_to_idx = {iid: i for i, iid in enumerate(self._item_ids)}
        n_users, n_items = len(self._user_ids), len(self._item_ids)

        self._build_index(user_codes, item_codes, n_users, n_items)

        self._users = _EntityFeatures(
            "user", self.user_representations, self.user_identity,
            self.normalize_features, self.user_components,
        )
        self._items = _EntityFeatures(
            "item", self.item_representations, self.item_identity,
            self.normalize_features, self.item_components,
        )
        self._users.fit(self._user_ids, self._user_to_idx)
        self._items.fit(self._item_ids, self._item_to_idx)

        interaction_matrix = sp.coo_matrix(
            (np.ones(len(user_codes), dtype=np.float32), (user_codes, item_codes)),
            shape=(n_users, n_items),
        )
        self.model = LightFM(
            no_components=self.no_components,
            loss=self.loss,
            learning_rate=self.learning_rate,
            learning_schedule=self.learning_schedule,
            max_sampled=self.max_sampled,
            user_alpha=self.user_alpha,
            item_alpha=self.item_alpha,
            random_state=self.seed,
        )
        self.model.fit(
            interaction_matrix,
            user_features=self._users.matrix(self._user_ids),
            item_features=self._items.matrix(self._item_ids),
            epochs=self.epochs,
            num_threads=self.num_threads,
        )
        self._fitted = True
        return self

    def _build_index(
        self, user_codes: np.ndarray, item_codes: np.ndarray, n_users: int, n_items: int
    ) -> None:
        """CSR das interações (para excluir vistos) e popularidade dos itens."""
        order = np.lexsort((item_codes, user_codes))
        users, items = user_codes[order], item_codes[order]
        self._indptr = np.concatenate(
            [[0], np.cumsum(np.bincount(users, minlength=n_users))]
        ).astype(np.int64)
        self._indices = items.astype(np.int64)
        self._item_degree = np.bincount(item_codes, minlength=n_items).astype(np.float32)

    # ------------------------------------------------------------ recommend

    def recommend(
        self,
        user_id: Any,
        n_recommendations: int = 10,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> list[tuple[Any, float]]:
        """Devolve pares ``(item_id, score)`` do maior para o menor score.

        Para muitos usuários use ``recommend_many``, que prepara os candidatos
        uma única vez.
        """
        return self.recommend_many([user_id], n_recommendations, candidate_items)[user_id]

    def recommend_many(
        self,
        user_ids: Iterable[Any],
        n_recommendations: int = 10,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> dict[Any, list[tuple[Any, float]]]:
        """Versão em lote de ``recommend`` (implementação única).

        ``candidate_items=None`` usa os itens vistos no treino. Candidatos sem
        identidade treinada e sem vetor de conteúdo são ignorados.
        """
        self._check_fitted()
        if n_recommendations < 0:
            raise ValueError("n_recommendations cannot be negative")
        assert self._users is not None and self._items is not None
        assert self.model is not None

        user_ids = list(dict.fromkeys(user_ids))
        result: dict[Any, list[tuple[Any, float]]] = {uid: [] for uid in user_ids}
        if n_recommendations == 0:
            return result

        candidates = (
            list(self._item_ids) if candidate_items is None
            else list(dict.fromkeys(candidate_items))
        )
        cand_ids, item_bias, item_emb = self._item_table(candidates)
        if not cand_ids:
            return result
        top_n = min(n_recommendations, len(cand_ids))

        warm_idx = np.fromiter(
            (self._item_to_idx.get(i, -1) for i in cand_ids), dtype=np.int64, count=len(cand_ids)
        )

        scorable = [u for u in user_ids if self._users.is_scorable(u)]
        unscorable = [u for u in user_ids if not self._users.is_scorable(u)]

        for start in range(0, len(scorable), self.predict_batch_size):
            block = scorable[start : start + self.predict_batch_size]
            user_bias, user_emb = self.model.get_user_representations(self._users.matrix(block))
            scores = (
                np.asarray(user_emb, dtype=np.float32) @ item_emb.T
                + np.asarray(user_bias, dtype=np.float32)[:, None]
                + item_bias[None, :]
            )
            if self.exclude_seen:
                rows = np.fromiter(
                    (self._user_to_idx.get(u, -1) for u in block), dtype=np.int64, count=len(block)
                )
                self._mask_seen(scores, rows, warm_idx)
            for uid, row_scores in zip(block, scores):
                result[uid] = self._top_n(row_scores, cand_ids, top_n)

        if self.cold_start == "popularity" and unscorable:
            assert self._item_degree is not None
            popularity = np.where(
                warm_idx >= 0, self._item_degree[np.maximum(warm_idx, 0)], 0.0
            ).astype(np.float32)
            fallback = self._top_n(popularity, cand_ids, top_n)
            for uid in unscorable:
                result[uid] = list(fallback)
        return result

    def _item_table(
        self, candidates: list[Any]
    ) -> tuple[list[Any], np.ndarray, np.ndarray]:
        """Candidatos pontuáveis com seu viés e embedding (em blocos, p/ memória)."""
        assert self._items is not None and self.model is not None
        kept = [i for i in candidates if self._items.is_scorable(i)]
        biases, embeddings = [], []
        for start in range(0, len(kept), _ITEM_CHUNK):
            chunk = kept[start : start + _ITEM_CHUNK]
            bias, emb = self.model.get_item_representations(self._items.matrix(chunk))
            biases.append(np.asarray(bias, dtype=np.float32))
            embeddings.append(np.asarray(emb, dtype=np.float32))
        if not kept:
            return [], np.empty(0, np.float32), np.empty((0, self.no_components), np.float32)
        return kept, np.concatenate(biases), np.vstack(embeddings)

    def _mask_seen(
        self, scores: np.ndarray, user_rows: np.ndarray, warm_idx: np.ndarray
    ) -> None:
        """Põe -inf nos itens já vistos, in place. ``warm_idx``: item de treino
        de cada coluna (-1 se o candidato não foi visto no treino)."""
        assert self._indptr is not None and self._indices is not None
        column_of = np.full(len(self._item_ids), -1, dtype=np.int64)
        known = np.flatnonzero(warm_idx >= 0)
        column_of[warm_idx[known]] = known
        for row, user_row in enumerate(user_rows):
            if user_row < 0:
                continue
            seen = self._indices[self._indptr[user_row] : self._indptr[user_row + 1]]
            columns = column_of[seen]
            scores[row, columns[columns >= 0]] = -np.inf

    @staticmethod
    def _top_n(
        scores: np.ndarray, cand_ids: list[Any], top_n: int
    ) -> list[tuple[Any, float]]:
        if top_n < scores.size:
            top = np.argpartition(-scores, top_n - 1)[:top_n]
        else:
            top = np.arange(scores.size)
        # Ordenação estável no conjunto escolhido; empates no corte são arbitrários.
        top = top[np.argsort(-scores[top], kind="stable")]
        top = top[np.isfinite(scores[top])]
        return [(cand_ids[j], float(scores[j])) for j in top]

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _factorize(values: pd.Series) -> tuple[np.ndarray, list[Any]]:
        codes, uniques = pd.factorize(values, sort=False)
        return codes.astype(np.int64), uniques.tolist()

    @staticmethod
    def _require_columns(frame: pd.DataFrame, required: list[str], frame_name: str) -> None:
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{frame_name} is missing required columns: {missing}")

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit(run_data) before recommend(...)")