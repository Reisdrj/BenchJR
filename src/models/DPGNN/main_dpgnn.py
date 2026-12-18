from logging import getLogger
import sys
import os

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .config import Config
from src.models.DPGNN.data.dataset import create_datasets
from src.models.DPGNN.data.dataloader import construct_dataloader
from .trainer import Trainer
from .utils import init_seed, init_logger, dynamic_load
from .evaluator import Evaluator, sample_negatives_for_group


from dataclasses import dataclass
from typing import Any


def get_arguments():
    args = dict()

    for arg in sys.argv[1:]:
        arg_name, arg_value = arg.split('=')

        try:
            arg_value = int(arg_value)
        except ValueError:
            try:
                arg_value = float(arg_value)
            except ValueError:
                pass

        arg_name = arg_name.strip('-')
        args[arg_name] = arg_value

    return args


def _load_interactions_file(dataset_path, filename, positive_only=False):
    """
    Carrega interações a partir de um arquivo no formato:
        geek_token <TAB> job_token <TAB> label

    Se positive_only=True, mantém apenas as linhas com label == 1
    e força label=1 no DataFrame retornado (usado para o split de
    teste, cujo ground-truth de avaliação são os positivos).

    Se positive_only=False, preserva o label original de cada linha
    (usado para treino/valid, de onde só precisamos saber QUAIS pares
    geek-job já são positivos conhecidos, para excluí-los do sorteio
    de negativos do teste — ver item 2.2 da revisão).

    Retorna um DataFrame vazio (sem levantar erro) se o arquivo não
    existir, já que nem todo dataset necessariamente possui um split
    de valid, por exemplo.
    """

    path = os.path.join(
        dataset_path,
        filename
    )

    if not os.path.exists(path):
        return pd.DataFrame(columns=["geek_id", "job_id", "label"])

    rows = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:

            parts = line.strip().split("\t")

            if len(parts) < 3:
                continue

            geek_id, job_id, label = parts[:3]
            label = int(label)

            if positive_only and label != 1:
                continue

            rows.append({
                "geek_id": geek_id,
                "job_id": job_id,
                "label": 1 if positive_only else label,
            })

    return pd.DataFrame(rows)


def _load_test_interactions(dataset_path):
    """
    Carrega os positivos do teste a partir do data.test_g.

    O arquivo é esperado no formato:
        geek_token <TAB> job_token <TAB> label

    No CareerBuilder, neste ponto as interações de teste
    são consideradas positivas.
    """
    df = _load_interactions_file(
        dataset_path,
        "data.test_g",
        positive_only=True,
    )

    if df.empty:
        raise FileNotFoundError(
            f"Arquivo de teste não encontrado ou vazio: "
            f"{os.path.join(dataset_path, 'data.test_g')}"
        )

    return df


def _load_known_positive_pairs(dataset_path):
    """
    Carrega TODOS os pares geek-job já conhecidos como positivos em
    QUALQUER split (treino + valid + teste), agrupados nas duas
    direções (geek -> jobs e job -> geeks).

    Isso é usado para excluir do sorteio de negativos de teste
    qualquer par que o modelo já tenha visto como positivo em outro
    split (ex.: treino). Sem essa exclusão, um par positivo-no-treino
    poderia ser sorteado como negativo-no-teste apenas por não constar
    nesse split específico, penalizando injustamente um modelo que
    aprendeu corretamente aquele par (ver item 2.2 da revisão).

    Tenta ler os arquivos de treino, validação (geek e job) e teste
    (geek e job) que existirem; arquivos ausentes são simplesmente
    ignorados (ex.: nem todo dataset separa data.valid_g/data.valid_j).

    NOTA: os nomes abaixo devem bater com os arquivos efetivamente
    gerados pelo pipeline de exportação do dataset (ex.:
    export_to_dpgnn.py grava "data.train_all", não "data.train").
    Um nome de arquivo incorreto aqui não gera erro — apenas faz
    _load_interactions_file retornar um DataFrame vazio em silêncio,
    e a exclusão de positivos de treino do sorteio de negativos
    (item 2.2) deixa de ter efeito sem nenhum aviso. Por isso
    _load_known_positive_pairs loga quantas linhas positivas foram
    encontradas em cada arquivo candidato — confira esse log ao
    trocar de dataset ou de pipeline de exportação.
    """

    candidate_files = [
        "data.train_all",
        "data.valid_g",
        "data.valid_j",
        "data.test_g",
        "data.test_j",
    ]

    logger = getLogger()

    all_positive_rows = []

    for filename in candidate_files:
        df = _load_interactions_file(
            dataset_path,
            filename,
            positive_only=True,
        )
        # Log por arquivo: se um nome de arquivo estiver errado para o
        # pipeline de exportação usado, isso aparece aqui como "0 linhas"
        # em vez de falhar silenciosamente (ver nota acima sobre
        # data.train_all vs. data.train).
        logger.info(
            "[DIAG] known_positive_pairs | arquivo=%s | linhas_positivas=%d",
            filename,
            len(df),
        )
        if not df.empty:
            all_positive_rows.append(df)

    if not all_positive_rows:
        logger.warning(
            "[DIAG] known_positive_pairs: NENHUM positivo encontrado em "
            "nenhum dos arquivos candidatos (%s). A exclusão de "
            "positivos-de-treino do sorteio de negativos (item 2.2) NÃO "
            "terá efeito. Confira se os nomes em candidate_files batem "
            "com os arquivos reais gerados pelo pipeline de exportação "
            "do dataset.",
            candidate_files,
        )
        return {}, {}

    all_positive_df = pd.concat(
        all_positive_rows,
        ignore_index=True
    )

    geek2jobs = (
        all_positive_df
        .groupby("geek_id")["job_id"]
        .apply(set)
        .to_dict()
    )

    job2geeks = (
        all_positive_df
        .groupby("job_id")["geek_id"]
        .apply(set)
        .to_dict()
    )

    return geek2jobs, job2geeks


def _load_tokens(dataset_path, filename):
    """
    Carrega tokens sintéticos de geek.token ou job.token.
    """

    path = os.path.join(
        dataset_path,
        filename
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Arquivo de tokens não encontrado: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return [
            line.strip()
            for line in file
            if line.strip()
        ]


def _build_negative_test_file(
    test_positive_df,
    dataset_path,
    output_filename,
    direction="user",
    negative_ratio=4,
    random_state=42,
    known_positive_geek2jobs=None,
    known_positive_job2geeks=None,
):
    """
    Cria um arquivo de teste contendo positivos + negativos.

    direction='user':
        para cada geek, sorteia jobs negativos.

    direction='job':
        para cada job, sorteia geeks negativos.

    known_positive_geek2jobs / known_positive_job2geeks (opcional):
        pares geek-job já conhecidos como positivos em QUALQUER split
        (treino + valid + teste). Usados para excluir do sorteio de
        negativos qualquer item que o modelo já tenha visto como
        positivo fora do split de teste (ver item 2.2 da revisão).

    A amostragem em si é delegada a Evaluator.sample_negatives_for_group,
    a mesma função usada por Evaluator.negative_sample, para eliminar a
    duplicação de lógica que existia entre este módulo e o Evaluator
    (ver item 2.7 da revisão).

    O output mantém o formato esperado pelo DPGNNDataset:
        geek_token <TAB> job_token <TAB> label
    """

    rng = np.random.default_rng(
        random_state
    )

    geek_tokens = _load_tokens(
        dataset_path,
        "geek.token"
    )

    job_tokens = _load_tokens(
        dataset_path,
        "job.token"
    )

    samples = []

    if direction == "user":

        grouped = (
            test_positive_df
            .groupby("geek_id")["job_id"]
            .apply(set)
            .to_dict()
        )

        negatives_by_geek = sample_negatives_for_group(
            grouped_positive_ids=grouped,
            all_candidate_ids=job_tokens,
            known_positive_ids_by_group=known_positive_geek2jobs,
            negative_ratio=negative_ratio,
            rng=rng,
        )

        for geek_id, positive_jobs in grouped.items():

            # Positivos
            for job_id in positive_jobs:
                samples.append((geek_id, job_id, 1))

            # Negativos
            for job_id in negatives_by_geek.get(geek_id, []):
                samples.append((geek_id, str(job_id), 0))

    elif direction == "job":

        grouped = (
            test_positive_df
            .groupby("job_id")["geek_id"]
            .apply(set)
            .to_dict()
        )

        negatives_by_job = sample_negatives_for_group(
            grouped_positive_ids=grouped,
            all_candidate_ids=geek_tokens,
            known_positive_ids_by_group=known_positive_job2geeks,
            negative_ratio=negative_ratio,
            rng=rng,
        )

        for job_id, positive_geeks in grouped.items():

            # Positivos
            for geek_id in positive_geeks:
                samples.append((geek_id, job_id, 1))

            # Negativos
            for geek_id in negatives_by_job.get(job_id, []):
                samples.append((str(geek_id), job_id, 0))

    else:
        raise ValueError(
            "direction deve ser 'user' ou 'job'."
        )

    output_path = os.path.join(
        dataset_path,
        output_filename
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for geek_id, job_id, label in samples:

            file.write(
                f"{geek_id}\t{job_id}\t{label}\n"
            )

    return len(samples)


def _replace_test_files_with_negative_sampling(
    dataset_path,
    negative_ratio=4,
    random_state=42,
):
    """
    Cria:
        data.test_g_negative
        data.test_j_negative

    a partir dos positivos de data.test_g, excluindo do sorteio de
    negativos qualquer par geek-job já conhecido como positivo em
    QUALQUER split (treino + valid + teste) — ver item 2.2 da revisão.

    Retorna as quantidades geradas.
    """

    test_positive_df = _load_test_interactions(
        dataset_path
    )

    if test_positive_df.empty:
        raise ValueError(
            "Nenhuma interação positiva encontrada em data.test_g."
        )

    known_positive_geek2jobs, known_positive_job2geeks = (
        _load_known_positive_pairs(dataset_path)
    )

    # User -> Job
    n_user = _build_negative_test_file(
        test_positive_df,
        dataset_path,
        "data.test_g_negative",
        direction="user",
        negative_ratio=negative_ratio,
        random_state=random_state,
        known_positive_geek2jobs=known_positive_geek2jobs,
    )

    # Job -> User
    n_job = _build_negative_test_file(
        test_positive_df,
        dataset_path,
        "data.test_j_negative",
        direction="job",
        negative_ratio=negative_ratio,
        random_state=random_state,
        known_positive_job2geeks=known_positive_job2geeks,
    )

    return n_user, n_job


def _load_negative_test_datasets(
    config,
    pool,
):
    """
    Instancia DPGNNDataset diretamente usando os arquivos
    data.test_g_negative e data.test_j_negative.
    """

    dataset_class = dynamic_load(
        config,
        "src.models.DPGNN.data.dataset",
        "Dataset"
    )

    return (
        dataset_class(
            config,
            pool,
            "test_g_negative"
        ),
        dataset_class(
            config,
            pool,
            "test_j_negative"
        ),
    )


def _make_eval_loader(dataset, config):
    """
    Envolve um Dataset bruto em um DataLoader para avaliação.

    FIX: trainer.evaluate() espera iterar sobre batches (dicts de
    tensores com dimensão de batch). Passar um Dataset diretamente
    faz o loop iterar sample a sample, sem dimensão de batch — o que
    quebra o collect() do Evaluator (vira índice 0D) e também tende a
    zerar as métricas, pois nada nunca chega a formar um batch misto
    de positivos e negativos como o Evaluator espera agrupar.
    """

    return DataLoader(
        dataset,
        batch_size=config['eval_batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )


def _log_label_sanity_check(dataset, logger, name, sample_size=200):
    """
    DIAGNÓSTICO: confirma que o Dataset carregado a partir do
    arquivo *_negative realmente preserva a coluna de label (0/1)
    e não está sobrescrevendo tudo como positivo (label=1).

    Isso não altera o fluxo — apenas loga um aviso caso detecte
    que o dataset só contém uma classe, o que faria o
    _filter_illegal do Evaluator descartar todos os usuários.
    """

    n = min(sample_size, len(dataset))

    if n == 0:
        logger.warning(f"[DIAG] {name}: dataset vazio.")
        return

    labels = [
        dataset[i]['label'].item()
        for i in range(n)
    ]

    n_pos = sum(1 for l in labels if l == 1)
    n_neg = sum(1 for l in labels if l == 0)

    logger.info(
        f"[DIAG] {name} | amostra={n} | "
        f"pos={n_pos} | neg={n_neg}"
    )

    if n_neg == 0:
        logger.warning(
            f"[DIAG] {name}: nenhuma amostra negativa encontrada nos "
            f"primeiros {n} itens. Verifique se o Dataset está lendo "
            f"a coluna 'label' do arquivo *_negative corretamente "
            f"(pode estar sobrescrevendo tudo como label=1)."
        )
    elif n_pos == 0:
        logger.warning(
            f"[DIAG] {name}: nenhuma amostra positiva encontrada nos "
            f"primeiros {n} itens."
        )

@dataclass
class DPGNNArtifacts:
    """Tudo que o predict precisa depois do treino."""
    config: Any
    pool: Any
    trainer: Any
    logger: Any
    best_valid_score: Any


def train_dpgnn(
    model='DPGNN',
    config_dict=None,
    saved=True
) -> DPGNNArtifacts:
    """
    Config -> dados -> modelo -> treino.

    NÃO faz negative sampling e NÃO avalia: a avaliação do benchmark é
    feita fora, pelo RankingMetricsEvaluator, sobre as predições geradas
    por scoring.rank_candidates().
    """

    # ============================================================
    # CONFIG
    # ============================================================

    config = Config(
        model,
        config_dict=config_dict
    )

    init_seed(
        config['seed'],
        config['reproducibility']
    )

    # ============================================================
    # LOGGER
    # ============================================================

    init_logger(config)

    logger = getLogger()

    logger.info(config)

    # ============================================================
    # DATA
    # ============================================================

    pool = dynamic_load(
        config,
        'src.models.DPGNN.data.pool',
        'Pool'
    )(config)

    logger.info(pool)

    datasets = create_datasets(
        config,
        pool
    )

    for ds in datasets:
        logger.info(ds)

    # ============================================================
    # DATALOADERS (só o de treino é usado pelo trainer.fit)
    # ============================================================

    train_data, *_ = construct_dataloader(
        config,
        datasets
    )

    # ============================================================
    # MODEL
    # ============================================================

    net = dynamic_load(
        config,
        'model'
    )(config, pool).to(
        config['device']
    )

    logger.info(net)

    # ============================================================
    # TRAINER + TRAIN
    # ============================================================

    trainer = Trainer(
        config,
        net
    )

    best_valid_score = trainer.fit(
        train_data,
        saved=saved
    )

    return DPGNNArtifacts(
        config=config,
        pool=pool,
        trainer=trainer,
        logger=logger,
        best_valid_score=best_valid_score,
    )


def main_process(
    model='DPGNN',
    config_dict=None,
    saved=True,
    legacy_eval=False
):
    """
    Main process API for DPGNN (caminho legado / CLI).

    Fluxo:

        train_dpgnn (Config -> Dataset -> Treinamento)
          ↓
        [legacy_eval=True]
        Ground-truth positivo de teste
          ↓
        Negative sampling (excluindo positivos de treino/valid/teste)
          ↓
        Teste user -> job
        Teste job  -> user
          ↓
        Avaliação (Evaluator interno do DPGNN)

    Com legacy_eval=False só treina e devolve best_valid_score. O benchmark
    não usa este caminho: o runner chama train_dpgnn() no fit() e
    scoring.rank_candidates() no predict().
    """

    art = train_dpgnn(
        model,
        config_dict,
        saved
    )

    config = art.config
    pool = art.pool
    trainer = art.trainer
    logger = art.logger
    best_valid_score = art.best_valid_score

    if not legacy_eval:
        return {
            'best_valid_score': best_valid_score,
        }

    # ============================================================
    # NEGATIVE SAMPLING
    # ============================================================

    logger.info(
        "Creating negative-sampled test sets..."
    )

    dataset_path = config[
        'dataset_path'
    ]

    n_user, n_job = (
        _replace_test_files_with_negative_sampling(
            dataset_path=dataset_path,
            negative_ratio=4,
            random_state=42,
        )
    )

    logger.info(
        "Negative sampling complete | "
        "user->job=%d samples | "
        "job->user=%d samples",
        n_user,
        n_job
    )

    # ============================================================
    # NEGATIVE TEST DATASETS
    # ============================================================

    (
        test_data_g_negative,
        test_data_j_negative
    ) = _load_negative_test_datasets(
        config,
        pool
    )

    # DIAGNÓSTICO: confirma que os labels 0/1 foram preservados
    _log_label_sanity_check(
        test_data_g_negative, logger, "test_data_g_negative"
    )
    _log_label_sanity_check(
        test_data_j_negative, logger, "test_data_j_negative"
    )

    # FIX: envolver os Datasets brutos em DataLoaders antes de
    # passá-los para trainer.evaluate(), que espera iterar batches
    # (dicts de tensores com dimensão de batch), não samples soltos.
    test_loader_g_negative = _make_eval_loader(
        test_data_g_negative, config
    )
    test_loader_j_negative = _make_eval_loader(
        test_data_j_negative, config
    )

    # ============================================================
    # USER -> JOB
    # ============================================================

    test_result_g, test_result_str_g = (
        trainer.evaluate(
            test_loader_g_negative,
            load_best_model=True,
            reverse=False
        )
    )

    logger.info(
        "test for user result [all]: %s",
        test_result_str_g
    )

    # Relatório: recomendações do modelo (top-k por geek) vs. ground
    # truth (interações realmente positivas). Usa o mesmo uid2topk
    # (já mesclado e filtrado) que produziu test_result_g acima, para
    # garantir que o relatório é consistente com as métricas relatadas
    # — nada é recalculado aqui, só reorganizado para leitura humana.
    # trainer.evaluator._last_uid2topk fica disponível após qualquer
    # chamada de evaluator.evaluate() (chamada dentro de
    # trainer.evaluate() acima).
    recs_vs_gt_g = trainer.evaluator.export_recommendations_vs_ground_truth(
        trainer.evaluator._last_uid2topk,
        user_id2token=pool.geek_id2token,
        item_id2token=pool.job_id2token,
        top_k=config['topk'][0] if config['topk'] else 5,
        output_path=os.path.join(
            dataset_path, "recommendations_vs_ground_truth_user_to_job.csv"
        ),
        user_label='geek',
        item_label='job',
    )
    logger.info(
        "Recomendações (user->job) vs. ground truth: %d linhas | "
        "exemplo:\n%s",
        len(recs_vs_gt_g),
        recs_vs_gt_g.head(10).to_string(index=False) if not recs_vs_gt_g.empty else "(vazio)",
    )

    # ============================================================
    # JOB -> USER
    # ============================================================

    test_result_j, test_result_str_j = (
        trainer.evaluate(
            test_loader_j_negative,
            load_best_model=True,
            reverse=True
        )
    )

    logger.info(
        "test for job result [all]: %s",
        test_result_str_j
    )

    # Mesma lógica acima, mas para a direção job->geek: aqui o
    # "usuário" agrupador é o job (reverse=True em collect() usa
    # job_id como actor e geek_id como item_actor — ver Evaluator.collect),
    # então as tabelas de tradução e os rótulos de coluna são invertidos.
    recs_vs_gt_j = trainer.evaluator.export_recommendations_vs_ground_truth(
        trainer.evaluator._last_uid2topk,
        user_id2token=pool.job_id2token,
        item_id2token=pool.geek_id2token,
        top_k=config['topk'][0] if config['topk'] else 5,
        output_path=os.path.join(
            dataset_path, "recommendations_vs_ground_truth_job_to_user.csv"
        ),
        user_label='job',
        item_label='geek',
    )
    logger.info(
        "Recomendações (job->user) vs. ground truth: %d linhas | "
        "exemplo:\n%s",
        len(recs_vs_gt_j),
        recs_vs_gt_j.head(10).to_string(index=False) if not recs_vs_gt_j.empty else "(vazio)",
    )

    # ============================================================
    # RETURN
    # ============================================================

    return {
        'best_valid_score': best_valid_score,

        'best_valid_result_g': 0,
        'best_valid_result_j': 0,

        'test_result_g': test_result_g,
        'test_result_j': test_result_j,
    }


if __name__ == "__main__":

    args = get_arguments()

    main_process(
        model='DPGNN',
        config_dict=args
    )