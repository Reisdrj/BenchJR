"""Offline session recommender: autoencoder representations plus cosine kNN.

No UI, server, database, or interactive loop is included. Public API:
SessionAutoencoderKNN.fit(), recommend(), and predict_prefixes().
Dependencies: numpy, pandas, and PyTorch.
"""
from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SessionId = Hashable
ItemId = Hashable
Sessions = Mapping[SessionId, Sequence[ItemId]] | Iterable[Sequence[ItemId]]


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"[AUTOENCODER] Device selecionado: {DEVICE}")


@dataclass
class SessionKNNConfig:
    """Parameters for the encoder training and neighborhood ranking."""
    variant: str = "vae"  # ae, dae, vae
    representation: str = "interaction"  # interaction or content
    candidate_strategy: str = "last_item"  # last_item or any_input_item
    latent_dim: int = 150
    hidden_dim: int = 512
    max_items: int = 25  # used by content representation
    attention: bool = False
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float | None = None  # defaults: AE/DAE .01, VAE .001
    dae_noise_std: float = 0.5
    activity_l2: float = 1e-4
    early_stopping_patience: int = 2
    min_delta: float = 0.0
    n_neighbors: int = 100
    recommendation_size: int = 20
    reminder_ratio: float = 0.0
    reminder_location: str = "none"  # none, top, mid, bot, alt
    seed: int = 7
    device: str | None = None

    def __post_init__(self) -> None:
        self.variant = self.variant.lower()
        if self.variant not in {"ae", "dae", "vae"}:
            raise ValueError("variant must be 'ae', 'dae', or 'vae'")
        self.representation = self.representation.lower()
        if self.representation not in {"interaction", "content"}:
            raise ValueError("representation must be 'interaction' or 'content'")
        self.candidate_strategy = self.candidate_strategy.lower()
        if self.candidate_strategy not in {"last_item", "any_input_item"}:
            raise ValueError("candidate_strategy must be 'last_item' or 'any_input_item'")
        if min(self.latent_dim, self.hidden_dim, self.epochs, self.batch_size,
               self.n_neighbors, self.recommendation_size) < 1:
            raise ValueError("dimensions, epochs, batch size, neighbors, and cutoff must be positive")
        if self.max_items < 1:
            raise ValueError("max_items must be positive")
        if self.early_stopping_patience < 1 or self.dae_noise_std < 0 or self.activity_l2 < 0:
            raise ValueError("patience must be positive; noise and activity_l2 cannot be negative")
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.reminder_ratio <= 1:
            raise ValueError("reminder_ratio must be between 0 and 1")
        self.reminder_location = self.reminder_location.lower()
        if self.reminder_location not in {"none", "top", "mid", "bot", "alt"}:
            raise ValueError("reminder_location must be none, top, mid, bot, or alt")


class _Autoencoder(nn.Module):
    """Dense AE/DAE/VAE with the architecture used in the source notebooks."""
    def __init__(self, input_dim: int, config: SessionKNNConfig) -> None:
        super().__init__()
        self.variant = config.variant
        self.noise_std = config.dae_noise_std
        self.encoder_hidden = nn.Linear(input_dim, config.hidden_dim)
        self.attention = nn.Linear(config.hidden_dim, config.hidden_dim) if config.attention else None
        if self.variant == "vae":
            self.to_mean = nn.Linear(config.hidden_dim, config.latent_dim)
            self.to_logvar = nn.Linear(config.hidden_dim, config.latent_dim)
        else:
            self.to_latent = nn.Linear(config.hidden_dim, config.latent_dim)
        self.decoder_hidden = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder_output = nn.Linear(config.hidden_dim, input_dim)

    def _hidden(self, values: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.encoder_hidden(values))
        if self.attention is not None:
            hidden = hidden * torch.softmax(self.attention(hidden), dim=-1)
        return hidden

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self._hidden(values)
        if self.variant == "vae":
            return self.to_mean(hidden)  # deterministic inference via z_mean
        return torch.relu(self.to_latent(hidden))

    def forward(self, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
        inputs = target
        if self.variant == "dae" and self.training:
            inputs = torch.clamp(inputs + torch.randn_like(inputs) * self.noise_std, 0, 1)
        hidden = self._hidden(inputs)
        if self.variant == "vae":
            mean = self.to_mean(hidden)
            logvar = self.to_logvar(hidden)
            latent = mean
            if self.training:
                latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
            decoded = torch.sigmoid(self.decoder_output(torch.relu(self.decoder_hidden(latent))))
            return decoded, mean, logvar
        latent = torch.relu(self.to_latent(hidden))
        decoded = torch.sigmoid(self.decoder_output(torch.relu(self.decoder_hidden(latent))))
        return decoded, hidden


def _loss(outputs: tuple[torch.Tensor, ...], target: torch.Tensor,
          config: SessionKNNConfig) -> torch.Tensor:
    if config.variant in {"ae", "dae"}:
        pred, hidden = outputs
        eps = torch.finfo(pred.dtype).eps
        log_t = torch.log(target.clamp_min(eps))
        log_p = torch.log(pred.clamp_min(eps))
        # The original AE/DAE notebook uses KL divergence for reconstruction.
        reconstruction = torch.where(target > 0, target * (log_t - log_p), 0.0)
        reconstruction = reconstruction.sum(dim=1).mean()
        return reconstruction + config.activity_l2 * hidden.pow(2).sum(dim=1).mean()
    pred, mean, logvar = outputs
    reconstruction = nn.functional.binary_cross_entropy(
        pred, target, reduction="none"
    ).sum(dim=1)
    kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=1)
    return (reconstruction + kl).mean()


def sessionize_events(events: pd.DataFrame, *, user_col: str, item_col: str,
                      timestamp_col: str, session_col: str = "session_id",
                      gap_minutes: int = 30) -> pd.DataFrame:
    """Assign IDs at user changes or inactivity gaps; numeric times mean Unix seconds."""
    missing = {user_col, item_col, timestamp_col} - set(events.columns)
    if missing:
        raise ValueError(f"missing event columns: {sorted(missing)}")
    if gap_minutes < 1:
        raise ValueError("gap_minutes must be positive")
    frame = events.sort_values([user_col, timestamp_col], kind="stable").reset_index(drop=True).copy()
    previous = frame.groupby(user_col, sort=False)[timestamp_col].shift(1)
    times = frame[timestamp_col]
    if pd.api.types.is_numeric_dtype(times):
        gap = (times - previous) > gap_minutes * 60
    else:
        parsed = pd.to_datetime(times)
        prev_parsed = pd.to_datetime(previous)
        gap = (parsed - prev_parsed) > pd.Timedelta(minutes=gap_minutes)
    new_user = frame[user_col].ne(frame[user_col].shift(1))
    frame[session_col] = (new_user | gap.fillna(True)).cumsum().astype("int64")
    return frame


def split_last_n_days(events: pd.DataFrame, *, session_col: str, item_col: str,
                      timestamp_col: str, days: int = 14,
                      min_test_session_length: int = 2,
                      remove_unseen_test_items: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temporally hold out whole sessions from the final N days of the data."""
    missing = {session_col, item_col, timestamp_col} - set(events.columns)
    if missing:
        raise ValueError(f"missing event columns: {sorted(missing)}")
    if days < 1 or min_test_session_length < 1:
        raise ValueError("days and minimum test-session length must be positive")
    frame = events.copy()
    times = frame[timestamp_col]
    if pd.api.types.is_numeric_dtype(times):
        boundary = times.max() - days * 86400
    else:
        frame[timestamp_col] = pd.to_datetime(times)
        boundary = frame[timestamp_col].max() - pd.Timedelta(days=days)
    ends = frame.groupby(session_col, sort=False)[timestamp_col].max()
    test_ids = set(ends[ends >= boundary].index)
    test_mask = frame[session_col].isin(test_ids)
    train, test = frame.loc[~test_mask].copy(), frame.loc[test_mask].copy()
    if remove_unseen_test_items:
        known = set(train[item_col].dropna().unique())
        test = test.loc[test[item_col].isin(known)].copy()
    lengths = test.groupby(session_col)[item_col].size()
    valid_ids = set(lengths[lengths >= min_test_session_length].index)
    return train, test.loc[test[session_col].isin(valid_ids)].copy()


def sessions_from_frame(frame: pd.DataFrame, *, session_col: str, item_col: str,
                        timestamp_col: str | None = None) -> dict[SessionId, list[ItemId]]:
    """Convert event rows into ordered histories grouped by session ID."""
    missing = {session_col, item_col} - set(frame.columns)
    if missing:
        raise ValueError(f"missing session columns: {sorted(missing)}")
    ordered = frame
    if timestamp_col is not None:
        if timestamp_col not in frame:
            raise ValueError(f"missing timestamp column: {timestamp_col}")
        ordered = frame.sort_values([session_col, timestamp_col], kind="stable")
    return {sid: group[item_col].dropna().tolist()
            for sid, group in ordered.groupby(session_col, sort=False)}


def _normalize_sessions(sessions: Sessions) -> tuple[list[SessionId], list[list[ItemId]]]:
    if isinstance(sessions, Mapping):
        ids = list(sessions.keys())
        histories = [list(sessions[sid]) for sid in ids]
    else:
        histories = [list(history) for history in sessions]
        ids = list(range(len(histories)))
    kept_ids: list[SessionId] = []
    kept_histories: list[list[ItemId]] = []
    for sid, history in zip(ids, histories):
        clean = [item for item in history if item is not None and not pd.isna(item)]
        if clean:
            kept_ids.append(sid)
            kept_histories.append(clean)
    if not kept_histories:
        raise ValueError("at least one non-empty session is required")
    return kept_ids, kept_histories


class SessionAutoencoderKNN:
    """Fit session vectors, then recommend from their latent-space neighbors."""
    def __init__(self, config: SessionKNNConfig | None = None) -> None:
        self.config = config or SessionKNNConfig(device="cuda")
        self.device = torch.device(DEVICE)
        self.item_to_index: dict[ItemId, int] = {}
        self.index_to_item: list[ItemId] = []
        self.item_features: dict[ItemId, np.ndarray] = {}
        self.feature_dim = 0
        self.train_session_ids: list[SessionId] = []
        self.train_histories: list[list[ItemId]] = []
        self.train_vectors: np.ndarray | None = None
        self.train_embeddings: np.ndarray | None = None
        self.item_to_sessions: dict[ItemId, list[int]] = {}
        self.model: _Autoencoder | None = None
        self.history: list[dict[str, float]] = []

    def fit(self, train_sessions: Sessions,
            validation_sessions: Sessions | None = None, *,
            item_features: Mapping[ItemId, Sequence[float]] | None = None
            ) -> "SessionAutoencoderKNN":
        """Train encoder and cache full-session embeddings for the kNN stage.

        Pass an independent validation_sessions mapping for early stopping.
        If omitted, training data is also used to calculate validation loss.
        """
        self._seed(self.config.seed)
        self.train_session_ids, self.train_histories = _normalize_sessions(train_sessions)
        self.item_to_index = {}
        for history in self.train_histories:
            for item in history:
                if item not in self.item_to_index:
                    self.item_to_index[item] = len(self.item_to_index)
        self.index_to_item = [None] * len(self.item_to_index)
        for item, index in self.item_to_index.items():
            self.index_to_item[index] = item
        self.item_features = {}
        self.feature_dim = 0
        if self.config.representation == "content":
            if item_features is None:
                raise ValueError("item_features is required for content representation")
            self.item_features = {
                item: np.asarray(features, dtype=np.float32).reshape(-1)
                for item, features in item_features.items()
            }
            dimensions = {len(features) for features in self.item_features.values()}
            if len(dimensions) != 1 or not dimensions or 0 in dimensions:
                raise ValueError("item feature vectors must share one positive dimension")
            self.feature_dim = dimensions.pop()
            missing = [item for item in self.item_to_index if item not in self.item_features]
            if missing:
                raise ValueError(f"missing content features for {len(missing)} training items")
        self.train_vectors = self._vectorize_many(self.train_histories)

        if validation_sessions is None:
            valid_vectors = self.train_vectors
        else:
            _, valid_histories = _normalize_sessions(validation_sessions)
            valid_vectors = self._vectorize_many(valid_histories)

        self.model = _Autoencoder(self.train_vectors.shape[1], self.config).to(self.device)
        lr = self.config.learning_rate
        if lr is None:
            lr = 0.001 if self.config.variant == "vae" else 0.01
        optimizer = torch.optim.RMSprop(
            self.model.parameters(), lr=lr, alpha=0.9, eps=1e-7, momentum=0.0
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(self.train_vectors)),
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.config.seed),
        )
        best_loss = math.inf
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        self.history = []

        for epoch in range(self.config.epochs):
            self.model.train()
            train_losses: list[float] = []
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(self.model(batch), batch, self.config)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            val_loss = self._validation_loss(valid_vectors)
            self.history.append({"epoch": float(epoch + 1),
                                 "loss": float(np.mean(train_losses)),
                                 "val_loss": val_loss})
            if val_loss < best_loss - self.config.min_delta:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.early_stopping_patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.train_embeddings = self._encode(self.train_vectors)
        self._build_item_index()
        return self

    def recommend(self, input_items: Sequence[ItemId], *,
                  n_neighbors: int | None = None,
                  cutoff: int | None = None,
                  candidate_items: Iterable[ItemId] | None = None,
                  exclude_seen: bool = False,
                  exclude_session_id: SessionId | None = None) -> list[ItemId]:
        """Return ranked item IDs for one prefix."""
        return [item for item, _ in self.recommend_scored(
            input_items,
            n_neighbors=n_neighbors,
            cutoff=cutoff,
            candidate_items=candidate_items,
            exclude_seen=exclude_seen,
            exclude_session_id=exclude_session_id,
        )]

    def recommend_scored(self, input_items: Sequence[ItemId], *,
                         n_neighbors: int | None = None,
                         cutoff: int | None = None,
                         candidate_items: Iterable[ItemId] | None = None,
                         exclude_seen: bool = False,
                         exclude_session_id: SessionId | None = None
                         ) -> list[tuple[ItemId, float]]:
        """Return ``(item_id, score)`` pairs, preserving recommendation rank.

        ``candidate_items`` optionally restricts output to an eligible catalog.
        ``exclude_session_id`` prevents a user's own aggregated training
        profile from becoming its nearest neighbor in user-profile mode.
        """
        self._require_fitted()
        last_item = input_items[-1] if input_items else None
        if self.config.representation == "content":
            prefix = [item for item in input_items if item in self.item_features]
        else:
            prefix = [item for item in input_items if item in self.item_to_index]
        if not prefix:
            return []
        count = self.config.n_neighbors if n_neighbors is None else n_neighbors
        size = self.config.recommendation_size if cutoff is None else cutoff
        if count < 1 or size < 1:
            raise ValueError("n_neighbors and cutoff must be positive")
        query = self._encode(self._vectorize_one(prefix)[None, :])[0]
        if self.config.candidate_strategy == "last_item":
            candidates = list(self.item_to_sessions.get(last_item, []))
        else:
            candidate_set: set[int] = set()
            for item in prefix:
                candidate_set.update(self.item_to_sessions.get(item, []))
            candidates = sorted(candidate_set)
        if exclude_session_id is not None:
            candidates = [
                idx for idx in candidates
                if self.train_session_ids[idx] != exclude_session_id
            ]
        if not candidates:  # fallback for inputs outside the cleaned experiment data
            candidates = [
                idx for idx, sid in enumerate(self.train_session_ids)
                if exclude_session_id is None or sid != exclude_session_id
            ]
        if not candidates:
            return []
        similarities = self._cosine(query, self.train_embeddings[candidates])
        neighbor_order = np.argsort(-similarities, kind="stable")[:count]
        scores: dict[ItemId, float] = {}
        for neighbor_position in neighbor_order:
            train_index = candidates[int(neighbor_position)]
            similarity = float(similarities[int(neighbor_position)])
            for item in dict.fromkeys(self.train_histories[train_index]):
                scores[item] = scores.get(item, 0.0) + similarity
        if candidate_items is not None:
            allowed = set(candidate_items)
            scores = {item: score for item, score in scores.items() if item in allowed}
        if exclude_seen:
            seen = set(input_items)
            scores = {item: score for item, score in scores.items() if item not in seen}
        ranked = sorted(scores, key=scores.get, reverse=True)
        result = self._place_reminders(prefix, ranked)
        for item in ranked:
            if len(result) >= size:
                break
            if item not in result:
                result.append(item)
        result = result[:size]
        return [(item, float(scores[item])) for item in result if item in scores]

    def predict_prefixes(self, sessions: Sessions, *,
                         n_neighbors: int | None = None,
                         cutoff: int | None = None) -> list[dict[str, Any]]:
        """Create offline predictions at every prefix, leaving a target suffix."""
        self._require_fitted()
        ids, histories = _normalize_sessions(sessions)
        rows: list[dict[str, Any]] = []
        for sid, history in zip(ids, histories):
            for end in range(1, len(history)):
                prefix, remaining = history[:end], history[end:]
                position = "FIRST" if len(prefix) == 1 else "MID"
                if len(remaining) == 1:
                    position = "LAST"
                rows.append({
                    "session_id": sid,
                    "input_items": prefix,
                    "remaining_items": remaining,
                    "position": position,
                    "predictions": self.recommend(
                        prefix, n_neighbors=n_neighbors, cutoff=cutoff
                    ),
                })
        return rows

    def save(self, path: str | Path) -> None:
        """Persist model, vocabulary, and neighbor histories to a checkpoint."""
        self._require_fitted()
        torch.save({"config": asdict(self.config),
                    "state_dict": self.model.state_dict(),
                    "item_to_index": self.item_to_index,
                    "item_features": self.item_features,
                    "train_session_ids": self.train_session_ids,
                    "train_histories": self.train_histories}, Path(path))

    @classmethod
    def load(cls, path: str | Path, *, device: str | None = None) -> "SessionAutoencoderKNN":
        """Load a checkpoint produced by this module. Load only trusted files."""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        values = payload["config"]
        if device is not None:
            values["device"] = device
        recommender = cls(SessionKNNConfig(**values))
        recommender.item_to_index = payload["item_to_index"]
        recommender.item_features = payload.get("item_features", {})
        recommender.feature_dim = (
            len(next(iter(recommender.item_features.values())))
            if recommender.item_features else 0
        )
        recommender.index_to_item = [None] * len(recommender.item_to_index)
        for item, index in recommender.item_to_index.items():
            recommender.index_to_item[index] = item
        recommender.train_session_ids = payload["train_session_ids"]
        recommender.train_histories = payload["train_histories"]
        recommender.train_vectors = recommender._vectorize_many(recommender.train_histories)
        recommender.model = _Autoencoder(recommender.train_vectors.shape[1], recommender.config).to(recommender.device)
        recommender.model.load_state_dict(payload["state_dict"])
        recommender.model.eval()
        recommender.train_embeddings = recommender._encode(recommender.train_vectors)
        recommender._build_item_index()
        return recommender

    def _validation_loss(self, vectors: np.ndarray) -> float:
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for start in range(0, len(vectors), self.config.batch_size):
                batch = torch.from_numpy(vectors[start:start + self.config.batch_size]).to(self.device)
                losses.append(float(_loss(self.model(batch), batch, self.config).cpu()))
        return float(np.mean(losses)) if losses else math.inf

    def _vectorize_one(self, history: Sequence[ItemId]) -> np.ndarray:
        if self.config.representation == "content":
            rows = [self.item_features[item] for item in history if item in self.item_features]
            rows = rows[-self.config.max_items:][::-1]
            matrix = np.zeros((self.config.max_items, self.feature_dim), dtype=np.float32)
            if rows:
                matrix[:len(rows)] = np.stack(rows)
            return matrix.reshape(-1)
        vector = np.zeros(len(self.item_to_index), dtype=np.float32)
        for item in set(history):
            if item in self.item_to_index:
                vector[self.item_to_index[item]] = 1.0
        return vector

    def _vectorize_many(self, histories: Sequence[Sequence[ItemId]]) -> np.ndarray:
        if self.config.representation == "content":
            return np.stack([self._vectorize_one(history) for history in histories])
        matrix = np.zeros((len(histories), len(self.item_to_index)), dtype=np.float32)
        for row, history in enumerate(histories):
            for item in set(history):
                if item in self.item_to_index:
                    matrix[row, self.item_to_index[item]] = 1.0
        return matrix

    def _encode(self, vectors: np.ndarray) -> np.ndarray:
        self._require_model()
        result: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(vectors), self.config.batch_size):
                batch = torch.from_numpy(vectors[start:start + self.config.batch_size]).to(self.device)
                result.append(self.model.encode(batch).cpu().numpy())
        if not result:
            return np.empty((0, self.config.latent_dim), dtype=np.float32)
        return np.concatenate(result, axis=0)

    def _build_item_index(self) -> None:
        index: dict[ItemId, list[int]] = defaultdict(list)
        for session_index, history in enumerate(self.train_histories):
            for item in dict.fromkeys(history):
                index[item].append(session_index)
        self.item_to_sessions = dict(index)

    @staticmethod
    def _cosine(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        denom = np.maximum(np.linalg.norm(candidates, axis=1) * np.linalg.norm(query), 1e-12)
        return candidates @ query / denom

    def _place_reminders(self, prefix: Sequence[ItemId], ranked: Sequence[ItemId]) -> list[ItemId]:
        cfg = self.config
        if cfg.reminder_ratio == 0 or cfg.reminder_location == "none":
            return []
        reminder_count = math.floor(len(prefix) * cfg.reminder_ratio)
        novel_count = max(0, len(prefix) - reminder_count)
        seen = set(prefix)
        reminders: list[ItemId] = []
        novel: list[ItemId] = []
        for item in ranked:
            if len(reminders) < reminder_count and item in seen:
                reminders.append(item)
            elif len(novel) < novel_count and item not in seen:
                novel.append(item)
            if len(reminders) >= reminder_count and len(novel) >= novel_count:
                break
        if cfg.reminder_location == "top":
            return reminders + novel
        if cfg.reminder_location == "bot":
            return novel + reminders
        if cfg.reminder_location == "mid":
            half = len(novel) // 2
            return novel[half:] + reminders + novel[:half]
        if cfg.reminder_location == "alt":
            mixed: list[ItemId] = []
            for i in range(max(len(novel), len(reminders))):
                if i < len(novel):
                    mixed.append(novel[i])
                if i < len(reminders):
                    mixed.append(reminders[i])
            return mixed
        return []

    def _require_model(self) -> None:
        if self.model is None:
            raise RuntimeError("call fit() before using the recommender")

    def _require_fitted(self) -> None:
        self._require_model()
        if self.train_embeddings is None or self.train_vectors is None:
            raise RuntimeError("the recommender has no training vectors")

    @staticmethod
    def _seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def evaluate_prefix_predictions(predictions: Sequence[Mapping[str, Any]], *,
                                scenario: str = "next", max_k: int = 20) -> pd.DataFrame:
    """Compute nDCG, MRR, hit rate, and user coverage for next/all targets.

    MRR averages reciprocal rank over every relevant item in a row, as in the
    source repository. This helper does not implement its beyond-accuracy
    novelty, diversity, and serendipity metrics.
    """
    scenario = scenario.lower()
    if scenario not in {"next", "all"}:
        raise ValueError("scenario must be 'next' or 'all'")
    if max_k < 1 or not predictions:
        raise ValueError("max_k must be positive and predictions must not be empty")
    user_coverage = float(np.mean([
        bool(row.get("predictions", [])) for row in predictions
    ]))
    results: list[dict[str, float | int]] = []
    for k in range(1, max_k + 1):
        ndcgs: list[float] = []
        mrrs: list[float] = []
        hits: list[float] = []
        for row in predictions:
            remaining = list(row.get("remaining_items", []))
            relevant = list(dict.fromkeys(remaining[:1] if scenario == "next" else remaining))
            relevant_set = set(relevant)
            ranked = list(row.get("predictions", []))[:k]
            dcg = sum(1 / math.log2(rank + 1)
                      for rank, item in enumerate(ranked, 1) if item in relevant_set)
            ideal = min(len(relevant_set), k)
            idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal + 1))
            ndcgs.append(dcg / idcg if idcg else 0.0)
            ranks = [rank for rank, item in enumerate(ranked, 1) if item in relevant_set]
            mrrs.append(sum(1 / rank for rank in ranks) / len(relevant_set) if relevant_set else 0.0)
            hits.append(float(bool(ranks)))
        results.append({"k": k, "nDCG": float(np.mean(ndcgs)),
                        "MRR": float(np.mean(mrrs)), "HitRate": float(np.mean(hits)),
                        "UserCoverage": user_coverage})
    return pd.DataFrame(results)

