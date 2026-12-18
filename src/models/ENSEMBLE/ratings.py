"""
ratings.py — adaptado do RecSys Challenge 2016 (Cherishzhang, top-10)

Converte candidaturas binárias (apps.tsv) em scores numéricos baseados
em recência, e gera os arquivos intermediários consumidos pelo CF e CBF.

Entrada esperada (RunData):
    interactions  → UserID, JobID, ApplicationDate (opcional), Split
    jobs          → JobID, Title, Description, [WindowID]
    test_users    → UserID

Saídas (em output_dir/mdata/):
    inter_score.csv  — UserID → "JobID:score,..." (score por recência)
    inter_rec.csv    — candidatos diretos do histórico (filtrados por vagas ativas)
    pop_rec.csv      — vagas mais populares (fallback)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _score_by_recency(
    dates: pd.Series,
    ref_date: pd.Timestamp,
    tau_days: float = 14.0,
    max_score: int = 5,
) -> pd.Series:
    """
    Score inteiro 1..max_score por decaimento exponencial em relação a
    ref_date (ex.: data de corte do split). Absoluto, não relativo ao usuário.
    """
    if dates.isna().all():
        return pd.Series(1, index=dates.index)

    age_days = (ref_date - dates).dt.days.clip(lower=0).fillna(np.inf)
    w = np.exp(-age_days / tau_days)                      # 1.0 (hoje) -> 0.0 (antigo)
    return (1 + np.round((max_score - 1) * w)).astype(int)


def implicit_to_score(
    interactions: pd.DataFrame,
    test_users: pd.DataFrame,
    mdata_dir: Path,
    date_col: Optional[str] = "ApplicationDate",
    max_score: int = 5,
    tau_days: float = 14.0,
    ref_date: Optional[str] = None,
    all_users: bool = True,
) -> None:
    """
    Gera inter_score.csv: UserID -> "JobID:score,..." (ordenado por score desc).

    all_users=True usa o histórico de TODOS os usuários (necessário para o CF
    ter vizinhos e o LSI ter dados); a recomendação continua só para test_users
    nas etapas seguintes. 'interactions' deve conter apenas o período de treino.
    """
    logger.info("Gerando inter_score.csv...")

    df = interactions.copy()
    df["UserID"] = df["UserID"].astype(str)
    df["JobID"] = df["JobID"].astype(str)

    if not all_users:
        df = df[df["UserID"].isin(set(test_users["UserID"].astype(str)))]

    has_date = bool(date_col) and date_col in df.columns
    if has_date:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        ref = pd.Timestamp(ref_date) if ref_date is not None else df[date_col].max()
        df["score"] = _score_by_recency(df[date_col], ref, tau_days, max_score)
    else:
        df["score"] = 1

    # (user, job) repetido -> fica com o maior score
    df = df.groupby(["UserID", "JobID"], as_index=False)["score"].max()
    df = df.sort_values(["UserID", "score"], ascending=[True, False])
    df["term"] = df["JobID"] + ":" + df["score"].astype(str)

    result = (
        df.groupby("UserID")["term"].apply(",".join)
        .reset_index()
        .rename(columns={"term": "items"})
        .sort_values("UserID")
    )

    out = mdata_dir / "inter_score.csv"
    result.to_csv(out, sep="\t", index=False)
    logger.info("inter_score.csv salvo: %d usuários → %s", len(result), out)


def generate_inter_cands(
    jobs: pd.DataFrame,
    test_users: pd.DataFrame,
    mdata_dir: Path,
    window_id: Optional[int] = None,
) -> None:
    """
    Gera inter_rec.csv: vagas que o usuário candidatou E que estão ativas
    no período de teste (filtro por WindowID quando disponível).
    """
    logger.info("Gerando inter_rec.csv...")

    uid_set = set(test_users["UserID"].astype(str))

    # Determina vagas ativas
    if window_id is not None and "WindowID" in jobs.columns:
        active_items = set(jobs[jobs["WindowID"] == window_id]["JobID"].astype(str))
    else:
        # Sem janela temporal: todas as vagas são candidatas
        active_items = set(jobs["JobID"].astype(str))

    inter_score = pd.read_csv(mdata_dir / "inter_score.csv", sep="\t", index_col=0)
    inter_score.index = inter_score.index.astype(str)
    inter_score = inter_score[inter_score.index.isin(uid_set)]

    user_rec: dict[str, list[str]] = {}
    for uid, row in inter_score.iterrows():
        filtered = [
            term.split(":")[0]
            for term in str(row["items"]).split(",")
            if term.split(":")[0] in active_items
        ]
        if filtered:
            user_rec[str(uid)] = filtered

    result = pd.DataFrame(
        {"UserID": list(user_rec.keys()),
         "items":  [",".join(v) for v in user_rec.values()]}
    ).sort_values("UserID")

    out = mdata_dir / "inter_rec.csv"
    result.to_csv(out, sep="\t", index=False)
    logger.info("inter_rec.csv salvo: %d usuários → %s", len(result), out)


def generate_pop_cands(
    interactions: pd.DataFrame,
    jobs: pd.DataFrame,
    mdata_dir: Path,
    window_id: Optional[int] = None,
    top_n: int = 100,
) -> None:
    """
    Gera pop_rec.csv: vagas mais populares (por volume de candidaturas),
    restrito às vagas ativas. Usado como fallback quando CF/CBF não
    geram candidatos suficientes.
    """
    logger.info("Gerando pop_rec.csv...")

    if window_id is not None and "WindowID" in jobs.columns:
        active_items = set(jobs[jobs["WindowID"] == window_id]["JobID"].astype(str))
    else:
        active_items = set(jobs["JobID"].astype(str))

    df = interactions.copy()
    df["JobID"] = df["JobID"].astype(str)
    df = df[df["JobID"].isin(active_items)]

    pop = (
        df.groupby("JobID")["UserID"]
        .count()
        .reset_index()
        .rename(columns={"UserID": "pop"})
        .sort_values("pop", ascending=False)
        .head(top_n)
    )

    out = mdata_dir / "pop_rec.csv"
    pop.to_csv(out, sep="\t", index=False)
    logger.info("pop_rec.csv salvo: %d vagas → %s", len(pop), out)


def run_ratings_pipeline(
    interactions: pd.DataFrame,
    jobs: pd.DataFrame,
    test_users: pd.DataFrame,
    mdata_dir: Path,
    window_id: Optional[int] = None,
    date_col: str = "ApplicationDate",
    tau_days: float = 14.0,
    ref_date: Optional[str] = None,
) -> None:
    mdata_dir.mkdir(parents=True, exist_ok=True)
    implicit_to_score(
        interactions, test_users, mdata_dir,
        date_col=date_col, tau_days=tau_days, ref_date=ref_date,
    )
    generate_inter_cands(jobs, test_users, mdata_dir, window_id=window_id)
    generate_pop_cands(interactions, jobs, mdata_dir, window_id=window_id)