"""
cf_pattern.py — adaptado do RecSys Challenge 2016 (Cherishzhang, top-10)

Collaborative Filtering via LSI (Latent Semantic Indexing).

Ideia: trata o histórico de candidaturas de cada usuário como um
"documento" onde as palavras são os IDs das vagas. Usuários com
perfis de candidatura similares (mesmas vagas ou vagas co-ocorrentes)
ficam próximos no espaço LSI.

Entrada:
    mdata_dir/inter_score.csv  — gerado por ratings.py

Saídas:
    models_dir/lsi/item.dict.lsi   — dicionário gensim
    models_dir/lsi/cf.lsi.model    — modelo LSI treinado
    mdata_dir/user_similar_cf.csv  — vizinhos por usuário
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from gensim import corpora, models, similarities

logger = logging.getLogger(__name__)

_DICT_FILE  = "item.dict.lsi"
_MODEL_FILE = "cf.lsi.model"


def _load_inter_score(mdata_dir: Path) -> pd.DataFrame:
    path = mdata_dir / "inter_score.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"inter_score.csv não encontrado em {mdata_dir}. "
            "Execute ratings.run_ratings_pipeline() primeiro."
        )
    df = pd.read_csv(path, sep="\t", index_col=0)
    df.index = df.index.astype(str)
    return df


def _rows_to_corpus(ratings: pd.DataFrame, col: str = "items") -> list[list[str]]:
    """
    Converte cada linha de inter_score em uma lista de tokens (job_ids).
    O score vira frequência: um item com score=3 aparece 3 vezes,
    dando mais peso na representação LSI.
    """
    corpus = []
    for _, row in ratings.iterrows():
        words: list[str] = []
        for term in str(row[col]).split(","):
            parts = term.split(":")
            if len(parts) != 2:
                continue
            iid, rat = parts[0], int(parts[1])
            words += [iid] * rat          # repete pelo score (recência)
        corpus.append(words)
    return corpus


def build_dictionary(mdata_dir: Path, models_dir: Path) -> None:
    """Constrói e salva o dicionário gensim a partir do inter_score."""
    logger.info("Construindo dicionário LSI...")
    ratings = _load_inter_score(mdata_dir)
    corpus  = _rows_to_corpus(ratings)

    dictionary = corpora.Dictionary(corpus)
    models_dir.mkdir(parents=True, exist_ok=True)
    dictionary.save(str(models_dir / _DICT_FILE))
    logger.info("Dicionário salvo: %d tokens únicos", len(dictionary))


def build_model(
    mdata_dir: Path,
    models_dir: Path,
    num_topics: int = 50,
) -> None:
    """Treina e salva o modelo LSI."""
    logger.info("Treinando modelo LSI (num_topics=%d)...", num_topics)

    ratings = _load_inter_score(mdata_dir)
    corpus  = _rows_to_corpus(ratings)

    dic = corpora.Dictionary.load(str(models_dir / _DICT_FILE))
    bow_corpus     = [dic.doc2bow(text) for text in corpus]
    tfidf          = models.TfidfModel(bow_corpus)
    corpus_tfidf   = tfidf[bow_corpus]

    lsi = models.LsiModel(corpus_tfidf, id2word=dic, num_topics=num_topics, random_seed=42)
    lsi.save(str(models_dir / _MODEL_FILE))
    logger.info("Modelo LSI salvo em %s", models_dir / _MODEL_FILE)


def user_similarity(
    mdata_dir: Path,
    models_dir: Path,
    test_users: pd.DataFrame,
    min_similarity: float = 0.1,
    top_n_neighbors: int = 30,
) -> None:
    logger.info("Computando similaridade entre usuários (CF)...")

    lsi     = models.LsiModel.load(str(models_dir / _MODEL_FILE))
    ratings = _load_inter_score(mdata_dir)
    dic     = corpora.Dictionary.load(str(models_dir / _DICT_FILE))

    uid_set = set(test_users["UserID"].astype(str))

    all_uids   = [str(u) for u in ratings.index]
    all_corpus = _rows_to_corpus(ratings)          # mesma ordem de ratings.index
    pos_by_uid = {u: i for i, u in enumerate(all_uids)}

    bow_corpus = [dic.doc2bow(text) for text in all_corpus]
    tfidf      = models.TfidfModel(bow_corpus)
    lsi_corpus = lsi[tfidf[bow_corpus]]
    index      = similarities.MatrixSimilarity(lsi_corpus, num_features=lsi.num_topics)

    out = mdata_dir / "user_similar_cf.csv"
    with open(out, "w") as fw:
        fw.write("UserID\tneighs\n")
        count = 0
        for uid in uid_set:
            if uid not in pos_by_uid:
                continue

            query_lsi = lsi[tfidf[bow_corpus[pos_by_uid[uid]]]]
            sims = np.asarray(index[query_lsi])

            k = min(top_n_neighbors + 1, len(sims))        # +1 para excluir o próprio
            top = np.argpartition(-sims, k - 1)[:k]
            top = top[np.argsort(-sims[top])]

            nei_list: list[str] = []
            for key in top:
                nid = all_uids[key]
                if nid == uid:
                    continue
                value = float(sims[key])
                if value < min_similarity:
                    break
                nei_list.append(f"{nid}:{round(value, 6)}")
                if len(nei_list) >= top_n_neighbors:
                    break

            if nei_list:
                fw.write(f"{uid}\t{','.join(nei_list)}\n")

            count += 1
            if count % 100 == 0:
                logger.info("CF: %d/%d usuários processados", count, len(uid_set))

    logger.info("user_similar_cf.csv salvo → %s", out)


def run_cf_pipeline(
    mdata_dir: Path,
    models_dir: Path,
    test_users: pd.DataFrame,
    num_topics: int = 200,
    min_similarity: float = 0.1,
    top_n_neighbors: int = 30,
) -> None:
    """Executa o pipeline completo de CF (chamado pelo runner)."""
    lsi_dir = models_dir / "lsi"
    build_dictionary(mdata_dir, lsi_dir)
    build_model(mdata_dir, lsi_dir, num_topics=num_topics)
    user_similarity(
        mdata_dir, lsi_dir, test_users,
        min_similarity=min_similarity,
        top_n_neighbors=top_n_neighbors,
    )
