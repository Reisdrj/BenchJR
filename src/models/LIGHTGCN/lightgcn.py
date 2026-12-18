"""LightGCN com ``torch_geometric.nn.models.LightGCN`` (módulo independente).

Este módulo não depende de ``lightgcn.py``: o grafo, o amostrador de negativos,
o treino e a recomendação estão todos aqui. Do PyG vêm apenas a tabela de
embeddings, a propagação (camadas ``LGConv`` com normalização simétrica
``D^-1/2 A D^-1/2`` e sem self-loops), a média das camadas e o termo BPR.

Contrato igual ao do ``UserKNN``: o argumento ``run_data`` de ``fit`` é
duck-typed e só ``train_interactions`` é lido, então as interações de teste
nunca são tocadas. Nomes de coluna seguem o padrão do framework
(``UserID`` / ``JobID``).

Exemplo::

    recommender = LightGCNPyG(
        interaction_user_col="UserID",
        interaction_item_col="JobID",
        embedding_dim=64,
        n_layers=3,
        epochs=100,
    ).fit(run_data)

    recommendations = recommender.recommend(
        user_id=42,
        n_recommendations=10,
        candidate_items=run_data.jobs["JobID"],
    )

Fidelidade ao LightGCN original (repositório gusye1234/LightGCN-PyTorch):

* o PyG inicializa embeddings com Xavier uniforme, e o repositório original
  usa ``Normal(0, 0.1)``; ``embedding_init="normal"`` (padrão) reinicializa a
  tabela do PyG como no original, e ``"xavier"`` mantém o padrão do PyG;
* o termo L2 é calculado aqui como no original
  (``0.5 * ||embeddings da camada 0 do batch||^2 / batch``), e
  ``recommendation_loss`` é chamado com ``lambda_reg=0``, para não depender da
  normalização de regularização da versão do PyG;
* amostrador do original: usuário uniforme, positivo uniforme entre os itens
  do usuário e negativo uniforme entre os itens que o usuário não consumiu.

Limitação do modelo (não da implementação): o LightGCN é transdutivo. Só
usuários e itens presentes em ``train_interactions`` têm embedding. Usuários
sem interação de treino e vagas candidatas sem interação de treino não podem
ser pontuados.

Requer ``torch_geometric`` (``pip install torch_geometric``).
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Optional

import numpy as np
import pandas as pd
import torch

try:
    from torch_geometric.nn import LightGCN as _PyGLightGCN
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "LightGCNPyG requer torch_geometric: pip install torch_geometric"
    ) from exc

logger = logging.getLogger(__name__)

ColdStart = Literal["none", "popularity"]
EmbeddingInit = Literal["normal", "xavier"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"[DPGNN] Device selecionado: {DEVICE}")

class LightGCNPyG:
    """Recomenda itens pontuados pelos embeddings do LightGCN do PyG.

    Args:
        interaction_user_col: Coluna de usuário em ``train_interactions``.
        interaction_item_col: Coluna de item em ``train_interactions``.
        embedding_dim: Tamanho dos embeddings de ID (paper: 64).
        n_layers: Número de camadas de propagação K (paper: 3).
        learning_rate: Taxa de aprendizado do Adam (paper: 1e-3).
        reg_weight: Peso do termo L2 nos embeddings da camada 0 (paper: 1e-4).
        batch_size: Triplas BPR por passo de otimização (original: 2048).
        epochs: Épocas de treino. Uma época sorteia tantas triplas quantas são
            as interações de treino. Não há validação aqui: o valor é fixo e
            deve ser calibrado com uma parte do treino, nunca com o teste.
        embedding_init: ``"normal"`` (original, ``Normal(0, 0.1)``) ou
            ``"xavier"`` (padrão do PyG).
        exclude_seen: Exclui das recomendações os itens presentes nas
            interações de treino do usuário-alvo.
        cold_start: O que fazer com usuários sem embedding. ``"none"``
            devolve ``[]`` (como o UserKNN sem vetor); ``"popularity"`` usa a
            popularidade no treino, o que NÃO é LightGCN e deve ser
            reportado como tal.
        seed: Semente da inicialização e do sorteio de negativos.
        device: Dispositivo do torch. ``None`` usa CUDA se disponível.
        predict_batch_size: Usuários pontuados por produto de matrizes em
            ``recommend_many``; limita a memória a ``batch x candidatos``.
        log_every: Loga a loss média a cada N épocas (0 desativa).
    """

    _MAX_NEGATIVE_TRIES = 100

    def __init__(
        self,
        interaction_user_col: str = "UserID",
        interaction_item_col: str = "JobID",
        embedding_dim: int = 64,
        n_layers: int = 5,
        learning_rate: float = 1e-3,
        reg_weight: float = 1e-4,
        batch_size: int = 2048,
        epochs: int = 50,
        embedding_init: EmbeddingInit = "normal",
        exclude_seen: bool = True,
        cold_start: ColdStart = "none",
        seed: int = 2020,
        device: Optional[str] = None,
        predict_batch_size: int = 256,
        log_every: int = 0,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than zero")
        if n_layers < 0:
            raise ValueError("n_layers cannot be negative")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if epochs < 0:
            raise ValueError("epochs cannot be negative")
        if predict_batch_size <= 0:
            raise ValueError("predict_batch_size must be greater than zero")
        if embedding_init not in ("normal", "xavier"):
            raise ValueError("embedding_init must be 'normal' or 'xavier'")
        if cold_start not in ("none", "popularity"):
            raise ValueError("cold_start must be 'none' or 'popularity'")

        self.interaction_user_col = interaction_user_col
        self.interaction_item_col = interaction_item_col
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.learning_rate = learning_rate
        self.reg_weight = reg_weight
        self.batch_size = batch_size
        self.epochs = epochs
        self.embedding_init = embedding_init
        self.exclude_seen = exclude_seen
        self.cold_start = cold_start
        self.seed = seed
        self.device = torch.device(
            device if device is not None else (DEVICE)
        )
        self.predict_batch_size = predict_batch_size
        self.log_every = log_every

        self._user_ids: list[Any] = []
        self._item_ids: list[Any] = []
        self._user_to_idx: dict[Any, int] = {}
        self._item_to_idx: dict[Any, int] = {}

        # Grafo de treino como índices inteiros (pares usuário-item únicos).
        self._users: Optional[np.ndarray] = None
        self._items: Optional[np.ndarray] = None
        # Visão CSR das interações, usada para excluir itens já vistos.
        self._indptr: Optional[np.ndarray] = None
        self._indices: Optional[np.ndarray] = None
        self._sorted_keys: Optional[np.ndarray] = None
        self._n_items_key: np.int64 = np.int64(0)
        self._item_degree: Optional[np.ndarray] = None

        # Embeddings finais (média das camadas), calculados uma vez no fim do fit.
        self._user_final: Optional[np.ndarray] = None
        self._item_final: Optional[np.ndarray] = None
        self.loss_history: list[float] = []
        self._fitted = False

    # ------------------------------------------------------------------ fit

    def fit(self, run_data: Any) -> LightGCNPyG:
        """Monta o grafo bipartido com as interações de treino e treina."""
        interactions = run_data.train_interactions
        self._require_columns(
            interactions,
            [self.interaction_user_col, self.interaction_item_col],
            "train_interactions",
        )

        # O grafo original é binário: linhas repetidas usuário-item viram uma
        # só aresta; do contrário, duplicatas inflariam graus e pesos.
        pairs = (
            interactions[[self.interaction_user_col, self.interaction_item_col]]
            .dropna()
            .drop_duplicates()
        )
        if pairs.empty:
            raise ValueError("train_interactions has no usable (user, item) rows")

        self._users, self._user_ids = self._factorize(pairs[self.interaction_user_col])
        self._items, self._item_ids = self._factorize(pairs[self.interaction_item_col])
        self._user_to_idx = {uid: i for i, uid in enumerate(self._user_ids)}
        self._item_to_idx = {iid: i for i, iid in enumerate(self._item_ids)}

        n_users, n_items = len(self._user_ids), len(self._item_ids)
        self._build_index(n_users, n_items)
        self._train(n_users, n_items)
        self._fitted = True
        return self

    def _train(self, n_users: int, n_items: int) -> None:
        assert self._users is not None and self._items is not None

        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

        edge_index = self._edge_index(n_users).to(self.device)
        net = _PyGLightGCN(
            num_nodes=n_users + n_items,
            embedding_dim=self.embedding_dim,
            num_layers=self.n_layers,
        ).to(self.device)
        if self.embedding_init == "normal":
            torch.nn.init.normal_(net.embedding.weight, std=0.1)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)

        self.loss_history = []
        for epoch in range(1, self.epochs + 1):
            users, pos, neg = self._sample_triplets(rng, n_users, n_items)
            order = rng.permutation(len(users))
            users, pos, neg = users[order], pos[order], neg[order]

            net.train()
            epoch_loss, n_batches = 0.0, 0
            for start in range(0, len(users), self.batch_size):
                stop = start + self.batch_size
                # Usuários ocupam [0, n_users); itens ocupam [n_users, n_users + n_items).
                u = torch.from_numpy(users[start:stop]).to(self.device)
                p = torch.from_numpy(pos[start:stop]).to(self.device) + n_users
                n = torch.from_numpy(neg[start:stop]).to(self.device) + n_users

                # Embeddings finais (média das camadas) de todos os nós.
                emb = net.get_embedding(edge_index)
                pos_scores = (emb[u] * emb[p]).sum(dim=1)
                neg_scores = (emb[u] * emb[n]).sum(dim=1)
                bpr = net.recommendation_loss(pos_scores, neg_scores, lambda_reg=0)

                # L2 nos embeddings da camada 0 do batch, como no original.
                ego = net.embedding.weight
                reg = 0.5 * (
                    ego[u].pow(2).sum() + ego[p].pow(2).sum() + ego[n].pow(2).sum()
                ) / float(len(u))
                loss = bpr + self.reg_weight * reg

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(bpr.detach())
                n_batches += 1

            mean_loss = epoch_loss / max(n_batches, 1)
            self.loss_history.append(mean_loss)
            if self.log_every and (epoch % self.log_every == 0 or epoch == self.epochs):
                logger.info(
                    "LightGCNPyG epoch %d/%d bpr=%.5f", epoch, self.epochs, mean_loss
                )

        net.eval()
        with torch.no_grad():
            final = net.get_embedding(edge_index)
        final = final.cpu().numpy().astype(np.float32, copy=False)
        self._user_final = final[:n_users]
        self._item_final = final[n_users:]

    def _edge_index(self, n_users: int) -> torch.Tensor:
        """Arestas nos dois sentidos, em um único espaço de nós."""
        assert self._users is not None and self._items is not None
        items = self._items + n_users
        rows = np.concatenate([self._users, items])
        cols = np.concatenate([items, self._users])
        return torch.from_numpy(np.vstack([rows, cols]).astype(np.int64))

    def _sample_triplets(
        self, rng: np.random.Generator, n_users: int, n_items: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Amostrador do original: usuário uniforme, positivo uniforme do
        usuário e negativo uniforme entre os itens que ele NÃO consumiu.

        Uma época sorteia tantas triplas quantas são as interações de treino.
        """
        assert self._users is not None and self._indptr is not None
        assert self._indices is not None
        n_samples = len(self._users)

        users = rng.integers(0, n_users, size=n_samples)
        counts = self._indptr[1:] - self._indptr[:-1]
        offsets = rng.integers(0, counts[users])
        pos = self._indices[self._indptr[users] + offsets]

        neg = rng.integers(0, n_items, size=n_samples)
        pending = np.flatnonzero(self._is_positive(users, neg))
        for _ in range(self._MAX_NEGATIVE_TRIES):
            if pending.size == 0:
                break
            neg[pending] = rng.integers(0, n_items, size=pending.size)
            pending = pending[self._is_positive(users[pending], neg[pending])]
        if pending.size:
            # Só acontece com usuários que consumiram (quase) todos os itens:
            # não há negativo válido, então as triplas deles são descartadas.
            keep = np.ones(n_samples, dtype=bool)
            keep[pending] = False
            users, pos, neg = users[keep], pos[keep], neg[keep]
        return users, pos, neg

    def _is_positive(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """True onde ``(usuário, item)`` é uma interação de treino."""
        assert self._sorted_keys is not None
        # Busca binária vetorizada sobre a chave global usuário * n_itens + item.
        keys = users.astype(np.int64) * self._n_items_key + items
        position = np.searchsorted(self._sorted_keys, keys)
        position = np.minimum(position, len(self._sorted_keys) - 1)
        return self._sorted_keys[position] == keys

    def _build_index(self, n_users: int, n_items: int) -> None:
        """CSR das interações (itens ordenados por usuário), chaves e graus."""
        assert self._users is not None and self._items is not None
        order = np.lexsort((self._items, self._users))
        users, items = self._users[order], self._items[order]
        self._indptr = np.concatenate(
            [[0], np.cumsum(np.bincount(users, minlength=n_users))]
        ).astype(np.int64)
        self._indices = items.astype(np.int64)
        self._n_items_key = np.int64(n_items)
        self._sorted_keys = users.astype(np.int64) * self._n_items_key + items
        self._item_degree = np.bincount(self._items, minlength=n_items).astype(np.float32)

    # ------------------------------------------------------------ recommend

    def recommend(
        self,
        user_id: Any,
        n_recommendations: int = 10,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> list[tuple[Any, float]]:
        """Devolve pares ``(item_id, score)`` do maior score para o menor.

        Devolve ``[]`` quando o usuário não tem embedding (e ``cold_start`` é
        ``"none"``) ou quando nenhum candidato tem embedding.
        """
        return self.recommend_many([user_id], n_recommendations, candidate_items)[user_id]

    def recommend_many(
        self,
        user_ids: Iterable[Any],
        n_recommendations: int = 10,
        candidate_items: Optional[Iterable[Any]] = None,
    ) -> dict[Any, list[tuple[Any, float]]]:
        """Versão em lote de ``recommend``; esta é a implementação única.

        O conjunto de candidatos é resolvido uma vez e os usuários são
        pontuados em blocos com um produto de matrizes.
        """
        self._check_fitted()
        if n_recommendations < 0:
            raise ValueError("n_recommendations cannot be negative")
        assert self._user_final is not None and self._item_final is not None

        user_ids = list(dict.fromkeys(user_ids))
        result: dict[Any, list[tuple[Any, float]]] = {uid: [] for uid in user_ids}
        if n_recommendations == 0:
            return result

        cand_idx = self._candidate_indices(candidate_items)
        if cand_idx.size == 0:
            return result
        cand_emb = self._item_final[cand_idx]
        top_n = min(n_recommendations, cand_idx.size)

        warm = [uid for uid in user_ids if uid in self._user_to_idx]
        cold = [uid for uid in user_ids if uid not in self._user_to_idx]

        for start in range(0, len(warm), self.predict_batch_size):
            block = warm[start : start + self.predict_batch_size]
            rows = np.fromiter((self._user_to_idx[u] for u in block), dtype=np.int64)
            scores = self._user_final[rows] @ cand_emb.T  # (bloco, candidatos)
            if self.exclude_seen:
                self._mask_seen(scores, rows, cand_idx)
            for uid, row_scores in zip(block, scores):
                result[uid] = self._top_n(row_scores, cand_idx, top_n)

        if self.cold_start == "popularity" and cold:
            assert self._item_degree is not None
            popularity = self._item_degree[cand_idx]
            fallback = self._top_n(popularity, cand_idx, top_n)
            for uid in cold:
                result[uid] = list(fallback)
        return result

    def _candidate_indices(self, candidate_items: Optional[Iterable[Any]]) -> np.ndarray:
        """Índices dos candidatos que têm embedding (ou seja, estão no grafo)."""
        if candidate_items is None:
            return np.arange(len(self._item_ids), dtype=np.int64)
        mapped = (self._item_to_idx.get(item) for item in dict.fromkeys(candidate_items))
        return np.array([i for i in mapped if i is not None], dtype=np.int64)

    def _mask_seen(
        self, scores: np.ndarray, user_rows: np.ndarray, cand_idx: np.ndarray
    ) -> None:
        """Põe -inf nos itens já vistos, in place. ``scores`` é (usuários, candidatos)."""
        assert self._indptr is not None and self._indices is not None
        # Índice do item no grafo -> coluna em ``scores`` (-1 se não é candidato).
        column_of = np.full(len(self._item_ids), -1, dtype=np.int64)
        column_of[cand_idx] = np.arange(cand_idx.size)
        for row, user_row in enumerate(user_rows):
            seen = self._indices[self._indptr[user_row] : self._indptr[user_row + 1]]
            columns = column_of[seen]
            scores[row, columns[columns >= 0]] = -np.inf

    def _top_n(
        self, scores: np.ndarray, cand_idx: np.ndarray, top_n: int
    ) -> list[tuple[Any, float]]:
        if top_n < scores.size:
            top = np.argpartition(-scores, top_n - 1)[:top_n]
        else:
            top = np.arange(scores.size)
        # Ordenação estável no conjunto escolhido; empates no corte são arbitrários.
        top = top[np.argsort(-scores[top], kind="stable")]
        top = top[np.isfinite(scores[top])]
        return [(self._item_ids[cand_idx[j]], float(scores[j])) for j in top]

    # -------------------------------------------------------------- helpers

    @staticmethod
    def _factorize(values: pd.Series) -> tuple[np.ndarray, list[Any]]:
        codes, uniques = pd.factorize(values, sort=False)
        return codes.astype(np.int64), uniques.tolist()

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