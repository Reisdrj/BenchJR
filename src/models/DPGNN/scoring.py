# """
# Predições do DPGNN no formato comum do benchmark:
# DataFrame[UserID, JobID, score], top-N por usuário sobre as vagas candidatas.
# """
# from __future__ import annotations

# import os
# from contextlib import contextmanager
# from logging import getLogger
# from typing import Any, Callable, Dict, Iterable, Optional

# import numpy as np
# import pandas as pd
# from torch.utils.data import DataLoader

# from .evaluator import Evaluator
# from .utils import dynamic_load

# logger = getLogger()


# class ScoreCaptureEvaluator(Evaluator):
#     """Não calcula métrica nenhuma: só guarda (geek_id, job_id, score) de cada batch."""

#     def __init__(self, config):
#         super().__init__(config)
#         self.captured = []

#     def collect(self, interaction, scores, reverse=False):
#         scores = scores.detach().cpu()
#         if scores.ndim == 0:
#             scores = scores.unsqueeze(0)
#         self.captured.append((
#             interaction["geek_id"].detach().cpu().numpy(),
#             interaction["job_id"].detach().cpu().numpy(),
#             scores.numpy().reshape(-1),
#         ))
#         return {}

#     def evaluate(self, uid2topk_list, group="all"):
#         return {}, ""  # sem métricas, sem escrever evaluation_results.txt


# @contextmanager
# def capture_scores(trainer, config):
#     original = trainer.evaluator
#     capture = ScoreCaptureEvaluator(config)
#     trainer.evaluator = capture
#     try:
#         yield capture
#     finally:
#         trainer.evaluator = original


# def _resolve(ids, token_fn, tok2id, label, min_coverage):
#     """Mapeia IDs do benchmark -> (id_benchmark, token, id_interno) e mede cobertura."""
#     ids = list(ids)
#     resolved = []
#     for raw in ids:
#         internal = tok2id.get(token_fn(raw))
#         if internal is not None:
#             resolved.append((raw, token_fn(raw), internal))
#     coverage = len(resolved) / max(len(ids), 1)
#     logger.info("[DPGNN] %s no vocabulário do modelo: %d/%d (%.1f%%)",
#                 label, len(resolved), len(ids), 100 * coverage)
#     if not resolved or coverage < min_coverage:
#         raise ValueError(
#             f"Cobertura de {label} = {coverage:.1%} (mínimo {min_coverage:.0%}). "
#             "Confira o mapeamento ID->token (user_token_fn/job_token_fn) e se o "
#             "exportador incluiu todos os itens candidatos em geek.token/job.token."
#         )
#     return resolved


# def rank_candidates(
#     *,
#     config,
#     pool,
#     trainer,
#     user_ids: Iterable,
#     job_ids: Iterable,
#     user_token_fn: Callable[[Any], str] = str,
#     job_token_fn: Callable[[Any], str] = str,
#     n_recommendations: int = 20,
#     user_chunk_size: int = 256,
#     seen_by_user: Optional[Dict[Any, set]] = None,
#     min_job_coverage: float = 0.99,
# ) -> pd.DataFrame:
#     dataset_class = dynamic_load(config, "src.models.DPGNN.data.dataset", "Dataset")
#     split_name = "test_g_candidates"  # mesmo padrão de nome de "test_g_negative"
#     pairs_path = os.path.join(config["dataset_path"], f"data.{split_name}")

#     # id interno 0 = padding (mesma convenção de Evaluator.negative_sample)
#     geek_tok2id = {str(t): i for i, t in enumerate(pool.geek_id2token) if i > 0}
#     job_tok2id = {str(t): i for i, t in enumerate(pool.job_id2token) if i > 0}

#     users = _resolve(user_ids, user_token_fn, geek_tok2id, "usuários", 0.0)
#     jobs = _resolve(job_ids, job_token_fn, job_tok2id, "vagas", min_job_coverage)

#     user_by_internal = {internal: raw for raw, _, internal in users}
#     job_by_internal = {internal: raw for raw, _, internal in jobs}
#     job_suffixes = [f"\t{tok}\t0\n" for _, tok, _ in jobs]

#     seen_index = None
#     if seen_by_user:
#         pairs = [(u, j) for u, js in seen_by_user.items() for j in js]
#         if pairs:
#             seen_index = pd.MultiIndex.from_tuples(pairs)

#     parts, first = [], True
#     try:
#         for start in range(0, len(users), user_chunk_size):
#             chunk = users[start:start + user_chunk_size]

#             # todos os pares (usuário do chunk x vaga candidata), label dummy 0
#             with open(pairs_path, "w", encoding="utf-8") as f:
#                 for _, utok, _ in chunk:
#                     f.write("".join(utok + s for s in job_suffixes))

#             dataset = dataset_class(config, pool, split_name)
#             loader = DataLoader(
#                 dataset, batch_size=config["eval_batch_size"],
#                 shuffle=False, num_workers=0, pin_memory=False,
#             )

#             with capture_scores(trainer, config) as capture:
#                 # checkpoint é carregado só no 1º chunk; depois o modelo já está com os pesos "best"
#                 trainer.evaluate(loader, load_best_model=first, reverse=False)
#             first = False

#             if not capture.captured:
#                 raise RuntimeError("trainer.evaluate não passou por evaluator.collect().")
#             g, j, s = (np.concatenate(x) for x in zip(*capture.captured))

#             expected = len(chunk) * len(jobs)
#             if len(s) != expected:
#                 logger.warning("[DPGNN] chunk %d: esperados %d pares, pontuados %d",
#                                start // user_chunk_size, expected, len(s))

#             df = pd.DataFrame({"g": g, "j": j, "score": s.astype(float)})
#             df = df[df["g"].isin(user_by_internal) & df["j"].isin(job_by_internal)].copy()
#             df["UserID"] = df["g"].map(user_by_internal)
#             df["JobID"] = df["j"].map(job_by_internal)

#             if seen_index is not None:
#                 pair_index = pd.MultiIndex.from_frame(df[["UserID", "JobID"]])
#                 df = df[~pair_index.isin(seen_index)]

#             top = (
#                 df.sort_values("score", ascending=False, kind="mergesort")
#                   .groupby("UserID", sort=False)
#                   .head(n_recommendations)
#             )
#             parts.append(top[["UserID", "JobID", "score"]])
#     finally:
#         if os.path.exists(pairs_path):
#             os.remove(pairs_path)

#     result = pd.concat(parts, ignore_index=True)
#     logger.info("[DPGNN] predições: %d linhas | %d usuários com ranking (de %d pedidos)",
#                 len(result), result["UserID"].nunique(), len(list(user_ids)))
#     return result[["UserID", "JobID", "score"]]


# NEW
"""
Predições do DPGNN no formato comum do benchmark:
DataFrame[UserID, JobID, score], top-N por usuário sobre as vagas candidatas.

score(u, j) = u_a·i_p + u_p·i_a = [u_a ; u_p] · [i_p ; i_a]. A propagação do grafo roda
UMA vez; o ranking é matmul + top-k por chunk de usuários, sem arquivo/Dataset/DataLoader.
"""
from __future__ import annotations

from logging import getLogger
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
import torch

logger = getLogger()


def _resolve(ids, token_fn, tok2id, label, min_coverage):
    """IDs do benchmark -> (id_benchmark, token, id_interno); mede cobertura."""
    ids = list(ids)
    resolved = []
    for raw in ids:
        tok = token_fn(raw)
        internal = tok2id.get(tok)
        if internal is not None:
            resolved.append((raw, tok, internal))
    coverage = len(resolved) / max(len(ids), 1)
    logger.info("[DPGNN] %s no vocabulário do modelo: %d/%d (%.1f%%)",
                label, len(resolved), len(ids), 100 * coverage)
    if not resolved or coverage < min_coverage:
        raise ValueError(
            f"Cobertura de {label} = {coverage:.1%} (mínimo {min_coverage:.0%}). "
            "Confira o mapeamento ID->token (user_token_fn/job_token_fn) e se o "
            "exportador incluiu todos os itens candidatos em geek.token/job.token."
        )
    return resolved


def _seen_index(seen_pairs: pd.DataFrame, user_raw, job_raw):
    """Pares vistos -> (linhas, colunas) na matriz [usuários, vagas], ordenados por linha."""
    upos = pd.Series(np.arange(len(user_raw)), index=user_raw)
    jpos = pd.Series(np.arange(len(job_raw)), index=job_raw)
    r = upos.reindex(seen_pairs["UserID"].to_numpy()).to_numpy()
    c = jpos.reindex(seen_pairs["JobID"].to_numpy()).to_numpy()
    ok = ~(np.isnan(r) | np.isnan(c))
    r, c = r[ok].astype(np.int64), c[ok].astype(np.int64)
    order = np.argsort(r, kind="stable")
    return r[order], c[order]


def rank_candidates(
    *,
    config,
    pool,
    trainer,
    user_ids: Iterable,
    job_ids: Iterable,
    user_token_fn: Callable[[Any], str] = str,
    job_token_fn: Callable[[Any], str] = str,
    n_recommendations: int = 20,
    user_chunk_size: int = 1024,
    max_score_mb: int = 512,                 # teto da matriz de scores [chunk, J]
    seen_pairs: Optional[pd.DataFrame] = None,   # colunas UserID, JobID
    min_job_coverage: float = 0.99,
    use_autocast: bool = False,              # True reproduz o autocast do trainer.evaluate (CUDA)
) -> pd.DataFrame:
    user_ids = list(user_ids)
    n_requested = len(user_ids)

    # id interno 0 = padding
    geek_tok2id = {str(t): i for i, t in enumerate(pool.geek_id2token) if i > 0}
    job_tok2id = {str(t): i for i, t in enumerate(pool.job_id2token) if i > 0}
    users = _resolve(user_ids, user_token_fn, geek_tok2id, "usuários", 0.0)
    jobs = _resolve(job_ids, job_token_fn, job_tok2id, "vagas", min_job_coverage)

    user_raw = np.asarray([r for r, _, _ in users])
    job_raw = np.asarray([r for r, _, _ in jobs])
    k = min(n_recommendations, len(jobs))
    chunk = max(1, min(user_chunk_size, int(max_score_mb * 2**20) // (4 * len(jobs))))

    seen_rows = seen_cols = None
    if seen_pairs is not None and len(seen_pairs):
        seen_rows, seen_cols = _seen_index(seen_pairs, user_raw, job_raw)

    trainer.load_best_model()
    model = trainer.model
    model.eval()
    dev = torch.device(trainer.device)

    u_idx = torch.tensor([i for *_, i in users], device=dev)
    j_idx = torch.tensor([i for *_, i in jobs], device=dev)

    parts = []
    with torch.no_grad():
        with torch.amp.autocast(device_type=dev.type,
                                enabled=use_autocast and dev.type == "cuda"):
            U_all, V_all = model.candidate_embeddings()
        U_all, V_all = U_all.float(), V_all.float()
        V = V_all[j_idx]                                   # [J, 2D]

        for start in range(0, len(users), chunk):
            stop = min(start + chunk, len(users))
            S = U_all[u_idx[start:stop]] @ V.T             # [c, J]

            if seen_rows is not None:
                lo, hi = np.searchsorted(seen_rows, [start, stop])
                if hi > lo:
                    rr = torch.from_numpy(seen_rows[lo:hi] - start).to(dev)
                    cc = torch.from_numpy(seen_cols[lo:hi]).to(dev)
                    S[rr, cc] = float("-inf")

            vals, idx = torch.topk(S, k, dim=1)            # já em ordem decrescente
            vals, idx = vals.cpu().numpy(), idx.cpu().numpy()
            df = pd.DataFrame({
                "UserID": np.repeat(user_raw[start:stop], k),
                "JobID": job_raw[idx].ravel(),
                "score": vals.ravel().astype(float),
            })
            parts.append(df[np.isfinite(df["score"])])

    result = pd.concat(parts, ignore_index=True)
    logger.info("[DPGNN] predições: %d linhas | %d usuários com ranking (de %d pedidos) | chunk=%d",
                len(result), result["UserID"].nunique(), n_requested, chunk)
    return result[["UserID", "JobID", "score"]]