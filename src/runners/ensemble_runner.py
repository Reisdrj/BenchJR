"""
runner_cherishzhang.py

Runner que integra a solução do RecSys Challenge 2016 (Cherishzhang, top-10)
ao framework via BaseRunner.

Pipeline executado em run():
    prepare()  → ratings.py  : inter_score, inter_rec, pop_rec
    fit()      → cf_pattern  : dicionário + modelo LSI + user_similar_cf
                 cbf_pattern : Doc2Vec + item_similar_cbf
    predict()  → ensemble CBF + CF (solution5 do original)

Estratégia de recomendação (solution5):
    1. Vagas que o usuário candidatou diretamente (inter_rec) — até 25
    2. Complemento via ensemble CBF (0.95) + CF (0.05) — até 10
    3. Fallback: vagas populares (pop_rec) para completar até top_n

Parâmetros configuráveis via params:
    top_n            int   — tamanho do ranking final (default: 30)
    num_topics       int   — dimensões LSI (default: 50)
    min_similarity   float — limiar de vizinhança CF (default: 0.5)
    top_neighbors    int   — vizinhos CF considerados (default: 20)
    doc2vec_size     int   — dimensões Doc2Vec (default: 100)
    doc2vec_window   int   — janela Doc2Vec (default: 8)
    doc2vec_min_cnt  int   — min_count Doc2Vec (default: 2)
    cbf_top_n        int   — vizinhos CBF por vaga (default: 20)
    cbf_weight       float — peso CBF no ensemble (default: 0.95)
    cf_weight        float — peso CF no ensemble  (default: 0.05)
    window_id        int   — WindowID ativo (opcional)
    date_col         str   — coluna de data em interactions (default: "ApplicationDate")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.data.run_data import RunData
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner

logger = logging.getLogger(__name__)


# ── helpers internos ──────────────────────────────────────────────────────────

def _df2dict(df: pd.DataFrame, col: str = "items", topn: int = 100) -> Dict[str, list]:
    """Converte inter_score / user_similar / item_similar em dicts de lookup."""
    out: Dict[str, list] = {}
    for idx, row in df.iterrows():
        entries = []
        for term in str(row[col]).split(",")[:topn]:
            parts = term.split(":")
            if len(parts) != 2:
                continue
            try:
                entries.append([parts[0], float(parts[1])])
            except ValueError:
                continue
        out[str(idx)] = entries
    return out


def _load_csv_as_dict(path: Path, col: str, topn: int = 100) -> Dict[str, list]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, sep="\t", index_col=0, dtype=str)
    df.index = df.index.astype(str)
    return _df2dict(df, col=col, topn=topn)


def _active_job_ids(jobs: pd.DataFrame, window_id: Optional[int]) -> Optional[set]:
    """Vagas ativas no split. None = sem restrição (todas as vagas)."""
    if window_id is not None and "WindowID" in jobs.columns:
        return set(jobs[jobs["WindowID"] == window_id]["JobID"].astype(str))
    return None


def _ensemble_predict(
    test_users: pd.DataFrame,
    mdata_dir: Path,
    top_n: int = 30,
    cbf_weight: float = 0.95,
    cf_weight: float = 0.05,
    include_history: bool = False,      # re-recomendar vagas já candidatadas
    history_max: int = 25,
    cf_adds_candidates: bool = True,    # CF pode trazer vagas fora do radar do CBF
    active_ids: Optional[set] = None,
) -> pd.DataFrame:
    """
    Ranking final por usuário: [histórico opcional] + ensemble CBF/CF + popular.
    Retorna DataFrame[UserID, JobID, score] (score = posição invertida).
    """
    pop_rec     = pd.read_csv(mdata_dir / "pop_rec.csv", sep="\t", dtype=str)
    inter_score = _load_csv_as_dict(mdata_dir / "inter_score.csv",      col="items",  topn=100_000)
    user_sim    = _load_csv_as_dict(mdata_dir / "user_similar_cf.csv",  col="neighs", topn=1_000)
    item_sim    = _load_csv_as_dict(mdata_dir / "item_similar_cbf.csv", col="neighs", topn=1_000)
    pop_list    = list(pop_rec["JobID"].astype(str))

    inter_rec: Dict[str, list] = {}
    if include_history and (mdata_dir / "inter_rec.csv").exists():
        df = pd.read_csv(mdata_dir / "inter_rec.csv", sep="\t", index_col=0, dtype=str)
        df.index = df.index.astype(str)
        inter_rec = {u: str(v).split(",") for u, v in df["items"].items()}

    rows: list[Dict[str, Any]] = []

    for uid in test_users["UserID"].astype(str):
        history = inter_score.get(uid, [])
        seen = {iid for iid, _ in history}
        exclude = set() if include_history else seen

        # 1. Histórico direto (opcional)
        rec: list[str] = list(inter_rec.get(uid, []))[:history_max] if include_history else []
        in_rec = set(rec)

        # 2. Ensemble
        candi: Dict[str, list[float]] = {}          # iid -> [cbf, cf]

        for iid, rat in history:                    # CBF
            for sid, w in item_sim.get(iid, []):
                if sid in exclude:
                    continue
                c = candi.setdefault(sid, [0.0, 0.0])
                c[0] += rat * w

        for nid, w in user_sim.get(uid, []):        # CF
            for iid, rat in inter_score.get(nid, []):
                if iid in exclude:
                    continue
                if iid not in candi:
                    if not cf_adds_candidates:
                        continue
                    if active_ids is not None and iid not in active_ids:
                        continue
                    candi[iid] = [0.0, 0.0]
                candi[iid][1] += rat * w

        max_cbf = max((v[0] for v in candi.values()), default=0.0)
        max_cf  = max((v[1] for v in candi.values()), default=0.0)

        sorted_candi = sorted(
            candi.items(),
            key=lambda x: (cbf_weight * x[1][0] / (max_cbf + 1e-9)
                           + cf_weight * x[1][1] / (max_cf + 1e-9)),
            reverse=True,
        )
        for iid, _ in sorted_candi:
            if len(rec) >= top_n:
                break
            if iid not in in_rec:
                rec.append(iid)
                in_rec.add(iid)

        # 3. Fallback: popular (sem repetir o que o usuário já viu)
        for iid in pop_list:
            if len(rec) >= top_n:
                break
            if iid not in in_rec and iid not in exclude:
                rec.append(iid)
                in_rec.add(iid)

        for rank, iid in enumerate(rec[:top_n]):
            rows.append({"UserID": uid, "JobID": iid, "score": top_n - rank})

    return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])


# ── Runner ────────────────────────────────────────────────────────────────────

@MODEL_REGISTRY.register("ensemble")
class CherishzhangRunner(BaseRunner):
    """
    Ensemble CBF+CF baseado na solução top-10 do RecSys Challenge 2016.
    Dependências pesadas (gensim) são importadas dentro de fit/predict,
    não no topo — assim outros runners não pagam esse custo.
    """

    def prepare(self, data: RunData, output_dir: Path) -> None:
        from src.models.ENSEMBLE.ratings import run_ratings_pipeline

        run_ratings_pipeline(
            interactions=data.train_interactions,
            jobs=data.jobs,
            test_users=data.test_users,
            mdata_dir=output_dir / "mdata",
            window_id=self.params.get("window_id"),
            date_col=self.params.get("date_col", "ApplicationDate"),
            tau_days=self.params.get("tau_days", 14.0),
            ref_date=self.params.get("ref_date"),      # None = data máxima do treino
        )

    def fit(self, data: RunData, output_dir: Path) -> None:
        """Treina LSI (CF) e Doc2Vec (CBF) e computa similaridades."""
        from src.models.ENSEMBLE.cf_pattern  import run_cf_pipeline
        from src.models.ENSEMBLE.cbf_pattern import run_cbf_pipeline

        mdata_dir  = output_dir / "mdata"
        models_dir = output_dir / "models"

        logger.info("=== CF pipeline ===")
        run_cf_pipeline(
            mdata_dir=mdata_dir,
            models_dir=models_dir,
            test_users=data.test_users,
            num_topics=self.params.get("num_topics", 200),
            min_similarity=self.params.get("min_similarity", 0.1),
            top_n_neighbors=self.params.get("top_neighbors", 50),
        )

        logger.info("=== CBF pipeline ===")
        run_cbf_pipeline(
            jobs=data.jobs,
            mdata_dir=mdata_dir,
            models_dir=models_dir,
            window_id=self.params.get("window_id"),
            vector_size=self.params.get("doc2vec_size", 200),
            window_size=self.params.get("doc2vec_window", 8),
            min_count=self.params.get("doc2vec_min_cnt", 3),
            top_n=self.params.get("cbf_top_n", 20),
        )

    def predict(self, data: RunData, output_dir: Path) -> Optional[pd.DataFrame]:
        predictions = _ensemble_predict(
            test_users=data.test_users,
            mdata_dir=output_dir / "mdata",
            top_n=self.params.get("top_n", 30),
            cbf_weight=self.params.get("cbf_weight", 0.95),
            cf_weight=self.params.get("cf_weight", 0.05),
            include_history=self.params.get("include_history", False),
            history_max=self.params.get("history_max", 25),
            cf_adds_candidates=self.params.get("cf_adds_candidates", True),
            active_ids=_active_job_ids(data.jobs, self.params.get("window_id")),
        )

        out = output_dir / "predictions.csv"
        predictions.to_csv(out, index=False)
        logger.info("Predictions salvas → %s (%d linhas)", out, len(predictions))
        return predictions