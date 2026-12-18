"""
cbf_pattern.py — adaptado do RecSys Challenge 2016 (Cherishzhang, top-10)

Content-Based Filtering via Doc2Vec.

Ideia: representa cada vaga como um documento (Title + Description).
Vagas com conteúdo semelhante ficam próximas no espaço vetorial.
Para recomendar, busca vagas similares às que o usuário já candidatou.

Entrada:
    jobs DataFrame             — JobID, Title, Description
    mdata_dir/inter_score.csv  — gerado por ratings.py

Saídas:
    models_dir/doc2vec/d2v.model       — modelo Doc2Vec treinado
    mdata_dir/item_similar_cbf.csv     — vizinhos por vaga
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
import re
import numpy as np
from gensim.parsing.preprocessing import STOPWORDS

logger = logging.getLogger(__name__)

_MODEL_FILE = "d2v.model"
_SENT_PREFIX = "JOB_"


_TAG = re.compile(r"<[^>]+>")
_TOK = re.compile(r"[a-z0-9+#]+")      # mantém c++, c#


def tokenize(text: str) -> list[str]:
    text = _TAG.sub(" ", text.lower())
    return [t for t in _TOK.findall(text) if len(t) > 1 and t not in STOPWORDS]


class TaggedJobSentences:
    """
    Iterável lazy que converte o DataFrame de vagas em TaggedDocuments
    para o Doc2Vec. Cada vaga recebe a tag "JOB_<JobID>".

    Campos usados: Title + Description (concatenados).
    Tokens: split por espaço e vírgula — preserva o comportamento
    original do repo que usa title.split(",") + tags.split(",").
    """

    def __init__(self, jobs: pd.DataFrame) -> None:
        self.jobs = jobs

    def __iter__(self):
        for _, row in self.jobs.iterrows():
            title = str(row.get("Title", "") or "")
            desc  = str(row.get("Description", "") or "")

            tokens = tokenize(title) * 2 + tokenize(desc)   # título com mais peso
            if not tokens:
                continue

            job_id = str(row["JobID"])
            yield TaggedDocument(words=tokens, tags=[f"{_SENT_PREFIX}{job_id}"])


def build_doc2vec(
    jobs: pd.DataFrame,
    models_dir: Path,
    vector_size: int = 300,
    window: int = 8,          # ignorado com dm=0
    min_count: int = 3,
    workers: int = 1,         # 1 = reprodutível; com >1 o treino não é determinístico
    epochs: int = 50,
    dm: int = 0,              # PV-DBOW
    seed: int = 42,
) -> None:
    logger.info("Treinando Doc2Vec (dm=%d, vector_size=%d, epochs=%d)...", dm, vector_size, epochs)

    models_dir.mkdir(parents=True, exist_ok=True)
    docs = list(TaggedJobSentences(jobs))     # tokeniza uma vez só

    model = Doc2Vec(
        documents=docs,
        vector_size=vector_size,
        dm=dm,
        window=window,
        min_count=min_count,
        sample=1e-4,
        negative=5,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    model.save(str(models_dir / _MODEL_FILE))
    logger.info("Doc2Vec salvo em %s", models_dir / _MODEL_FILE)


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def get_similar_items(
    jobs: pd.DataFrame,
    mdata_dir: Path,
    models_dir: Path,
    top_n: int = 20,
    active_job_ids: Optional[set[str]] = None,
    batch_size: int = 512,
) -> None:
    logger.info("Computando similaridade entre vagas (CBF)...")

    model = Doc2Vec.load(str(models_dir / _MODEL_FILE))
    known = model.dv.key_to_index

    inter_score = pd.read_csv(mdata_dir / "inter_score.csv", sep="\t", index_col=0)
    iid_set: set[str] = set()
    for _, row in inter_score.iterrows():
        for term in str(row["items"]).split(","):
            parts = term.split(":")
            if parts and parts[0]:
                iid_set.add(parts[0])

    if active_job_ids is None:
        active_job_ids = set(jobs["JobID"].astype(str))

    # Candidatos: só vagas ativas que têm vetor
    active_ids = [j for j in active_job_ids if f"{_SENT_PREFIX}{j}" in known]
    # Consultas: vagas do histórico que têm vetor
    q_ids = [i for i in iid_set if f"{_SENT_PREFIX}{i}" in known]
    error_count = len(iid_set) - len(q_ids)

    out = mdata_dir / "item_similar_cbf.csv"
    if not active_ids or not q_ids:
        logger.warning("CBF: sem vagas ativas ou sem consultas com vetor.")
        with open(out, "w") as fw:
            fw.write("JobID\tneighs\n")
        return

    A = _unit(model.dv[[f"{_SENT_PREFIX}{j}" for j in active_ids]])
    Q = _unit(model.dv[[f"{_SENT_PREFIX}{i}" for i in q_ids]])
    k = min(top_n + 1, len(active_ids))      # +1 caso a própria vaga seja ativa

    with open(out, "w") as fw:
        fw.write("JobID\tneighs\n")
        for start in range(0, len(q_ids), batch_size):
            batch_ids = q_ids[start:start + batch_size]
            S = Q[start:start + batch_size] @ A.T
            top = np.argpartition(-S, k - 1, axis=1)[:, :k]

            for r, (iid, idxs) in enumerate(zip(batch_ids, top)):
                idxs = idxs[np.argsort(-S[r, idxs])]
                neigh = [
                    f"{active_ids[j]}:{round(float(S[r, j]), 6)}"
                    for j in idxs if active_ids[j] != iid
                ][:top_n]
                if neigh:
                    fw.write(f"{iid}\t{','.join(neigh)}\n")

            logger.info("CBF: %d/%d vagas processadas", min(start + batch_size, len(q_ids)), len(q_ids))

    logger.info("item_similar_cbf.csv salvo → %s | vagas sem vetor: %d", out, error_count)


def run_cbf_pipeline(
    jobs, mdata_dir, models_dir, window_id=None,
    vector_size: int = 300,
    window_size: int = 10,
    min_count: int = 3,
    top_n: int = 20,
) -> None:
    """Executa o pipeline completo de CBF (chamado pelo runner)."""
    doc2vec_dir = models_dir / "doc2vec"

    # Vagas ativas para filtrar vizinhos
    if window_id is not None and "WindowID" in jobs.columns:
        active_job_ids = set(jobs[jobs["WindowID"] == window_id]["JobID"].astype(str))
    else:
        active_job_ids = set(jobs["JobID"].astype(str))

    build_doc2vec(
        jobs=jobs,
        models_dir=doc2vec_dir,
        vector_size=vector_size,
        window=window_size,
        min_count=min_count,
    )
    get_similar_items(
        jobs=jobs,
        mdata_dir=mdata_dir,
        models_dir=doc2vec_dir,
        top_n=top_n,
        active_job_ids=active_job_ids,
    )