"""
Runner do DPGNN.

prepare()  igual ao original: export CSV/token/BERT para o formato do DPGNN.
fit()      treina via train_dpgnn() — sem negative sampling e sem avaliação
           interna (antes: main_process, que treinava e avaliava sozinho).
predict()  pontua test_users × data.jobs com o modelo treinado e devolve
           DataFrame[UserID, JobID, score] (top-N por usuário), o mesmo
           contrato dos runners UserKNN e careerBERT. As métricas são
           calculadas fora, pelo RankingMetricsEvaluator.

Dependências pesadas do DPGNN (torch/dgl) são importadas dentro de
fit/predict, não no topo — assim, rodar só outro runner não exige tê-las.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.data.run_data import RunData
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.loaders.dataset import Dataset
from src.loaders.export_DPGNN import build_bert_npy, export_dataset

logger = logging.getLogger(__name__)

# Parâmetros do runner (não pertencem ao config do DPGNN e não devem ir para ele).
# _RUNNER_PARAMS = {
#     "n_recommendations",   # tamanho do top-N devolvido por usuário (>= maior k do evaluator)
#     "user_chunk_size",     # usuários pontuados por vez (controla memória)
#     "exclude_seen",        # remove vagas já vistas em train_interactions
#     "min_job_coverage",    # fração mínima de data.jobs presente no vocabulário do DPGNN
# }

_RUNNER_PARAMS = {
    "n_recommendations",   # tamanho do top-N devolvido por usuário (>= maior k do evaluator)
    "user_chunk_size",     # máx. de usuários pontuados por vez
    "max_score_mb",        # teto de memória da matriz de scores [chunk, J]
    "exclude_seen",        # remove vagas já vistas em train_interactions
    "min_job_coverage",    # fração mínima de data.jobs presente no vocabulário do DPGNN
    "use_autocast",        # True reproduz o autocast do trainer.evaluate (só CUDA)
}

def _read_id_to_token(path: Path, id_col: str, wanted_ids) -> Dict[str, str]:
    """
    Lê <geek|job>_id_map.csv (gerado por build_bert_npy) e devolve
    {str(ID do benchmark): token do DPGNN}.

    Procura por nome as colunas `id_col` (UserID/JobID) e `token`. Se os nomes
    forem outros e o arquivo tiver 2 colunas, assume que a coluna do ID é a
    que mais coincide com os IDs presentes em `wanted_ids`.
    """
    df = pd.read_csv(path, dtype=str)
    wanted = {str(i) for i in wanted_ids}
    cols = list(df.columns)

    if id_col in cols and "token" in cols:
        id_c, tok_c = id_col, "token"
    elif len(cols) == 2:
        overlap = {c: df[c].isin(wanted).mean() for c in cols}
        id_c = max(overlap, key=overlap.get)
        tok_c = next(c for c in cols if c != id_c)
    else:
        raise ValueError(
            f"Não sei interpretar {path} (colunas: {cols}). "
            f"Esperado: '{id_col}' e 'token'."
        )

    mapping = dict(zip(df[id_c], df[tok_c]))
    hit = sum(1 for i in wanted if i in mapping)
    logger.info("[DPGNN] %s: %d/%d IDs do benchmark encontrados (colunas ID='%s', token='%s')",
                path.name, hit, len(wanted), id_c, tok_c)
    if hit == 0:
        raise ValueError(
            f"Nenhum ID do benchmark encontrado em {path} (colunas: {cols}). "
            f"Primeiras linhas:\n{df.head()}"
        )
    return mapping


@MODEL_REGISTRY.register("dpgnn")
class DPGNNRunner(BaseRunner):
    def __init__(self, params: Dict[str, Any]):
        super().__init__(params)
        self._art = None  # DPGNNArtifacts, preenchido no fit()

    def prepare(self, data: RunData, output_dir: Path) -> None:
        dataset = Dataset(resumes=data.users, jobs=data.jobs, interactions=data.interactions)
        export_dataset(dataset, out_dir=output_dir, split_col="Split")

        build_bert_npy(
            df=dataset.resumes,
            id_col="UserID",
            text_col="Description",
            token_file=output_dir / "geek.token",
            out_path=output_dir / "geek.bert.npy",
            id_map_file=output_dir / "geek_id_map.csv",
        )
        build_bert_npy(
            df=dataset.jobs,
            id_col="JobID",
            text_col="Description",
            token_file=output_dir / "job.token",
            out_path=output_dir / "job.bert.npy",
            id_map_file=output_dir / "job_id_map.csv",
        )

    def fit(self, data: RunData, output_dir: Path) -> None:
        import sys

        dpgnn_root = Path(__file__).resolve().parent.parent / "models" / "DPGNN"
        if str(dpgnn_root) not in sys.path:
            sys.path.insert(0, str(dpgnn_root))

        from src.models.DPGNN.main_dpgnn import train_dpgnn

        model_params = {k: v for k, v in self.params.items() if k not in _RUNNER_PARAMS}

        # saved=True é obrigatório: predict() carrega o checkpoint "best".
        self._art = train_dpgnn(
            model="DPGNN",
            config_dict={"dataset_path": str(output_dir), **model_params},
            saved=True,
        )

    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        if self._art is None:
            raise RuntimeError("O runner precisa executar fit() antes de predict().")

        from src.models.DPGNN.scoring import rank_candidates

        output_dir = Path(output_dir)

        # Mesmo protocolo dos outros runners: test_users × data.jobs.
        # Não usa test_interactions (ground-truth) para nada.
        users = data.test_users["UserID"].dropna().drop_duplicates().tolist()
        jobs = data.jobs["JobID"].dropna().drop_duplicates().tolist()

        user_map = _read_id_to_token(output_dir / "geek_id_map.csv", "UserID", users)
        job_map = _read_id_to_token(output_dir / "job_id_map.csv", "JobID", jobs)

        seen = None
        if self.params.get("exclude_seen", False):
            seen = (
                data.train_interactions[["UserID", "JobID"]]
                .drop_duplicates()
            )
            seen = seen[seen["UserID"].isin(set(users))]   # só os usuários que serão pontuados

        return rank_candidates(
            config=self._art.config,
            pool=self._art.pool,
            trainer=self._art.trainer,
            user_ids=users,
            job_ids=jobs,
            user_token_fn=lambda uid: user_map.get(str(uid)),
            job_token_fn=lambda jid: job_map.get(str(jid)),
            n_recommendations=self.params.get("n_recommendations", 20),
            user_chunk_size=self.params.get("user_chunk_size", 1024),
            max_score_mb=self.params.get("max_score_mb", 512),
            seen_pairs=seen,
            min_job_coverage=self.params.get("min_job_coverage", 0.97),
            use_autocast=self.params.get("use_autocast", False),
        )