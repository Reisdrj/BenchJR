"""
export_to_dpgnn.py

Converte os DataFrames carregados pelo seu DataLoader pessoal (resumes, jobs,
interactions, empacotados na sua classe Dataset) para o layout de arquivos
que o repositório RUCAIBox/DPGNN espera encontrar em `dataset_path`:

    geek.token, job.token
    data.train_all, data.train_all_add, data.train_g, data.train_j
    data.valid_g, data.valid_j, data.test_g, data.test_j
    data.user_add, data.job_add
    geek.bert.npy, job.bert.npy  (via build_bert_npy, função separada)

O código do PJFPool/PJFDataset/create_datasets/construct_dataloader NÃO
precisa ser alterado — esse script só materializa em disco o que aquele
código já sabe ler. Depois de rodar, basta apontar `dataset_path` (no
prop/overall.yaml do DPGNN) para a pasta de saída.

IMPORTANTE — decisões que este script toma por você e que precisam ser
conferidas contra os seus dados reais (todas marcadas com # ASSUNÇÃO):

  1. Rótulo (label) 0/1: RESOLVIDO — a fonte de interactions agora traz uma
     coluna própria já em 0/1 (default do parâmetro `label_col="label"`,
     ajuste se o nome real for outro). O script não infere mais o label a
     partir de `interaction_type`. Isso também é compatível com como o
     DPGNN treina de fato: `DPGNN.calculate_loss` (model.py) já espera
     `neg_geek`/`neg_job` — o negative sampling é feito internamente pelo
     pipeline de treino, então ter só interações positivas na base de
     dados de entrada é o formato esperado, não uma limitação.

  2. Perspectiva "geek" (_g) vs "job" (_j): no DPGNN original, essa
     distinção é sobre COMO o modelo é avaliado (ranquear vagas para um
     candidato vs. ranquear candidatos para uma vaga), não sobre um split
     diferente dos dados. Como o seu `Split` não distingue isso, este
     script grava o MESMO conteúdo de validação/teste nos arquivos _g e _j.
     Isso é uma aproximação razoável na ausência de um protocolo de
     avaliação diferente — mas é uma escolha, não um fato descoberto nos
     seus dados.

  3. user_add / job_add: DECISÃO CONSCIENTE — tratados como relação
     SIMÉTRICA (toda interação positiva alimenta as duas matrizes). Não é
     mais um fallback por falta de dado; é uma escolha deliberada porque a
     fonte de dados real não distingue quem iniciou a interação.
     Consequência técnica (documentada aqui para não se perder): no
     `DPGNN.get_norm_adj_mat` (model.py), o modelo mantém duas cópias
     deslocadas de cada nó (ativa / passiva, offset `n_all`).
     `user_add_matrix` só conecta a cópia ativa (`user_embedding_a`/
     `item_embedding_p`), `job_add_matrix` só conecta a cópia passiva
     (`user_embedding_p`/`item_embedding_a`). Com as duas matrizes
     idênticas, essas duas metades do grafo recebem o mesmo sinal de
     "quem iniciou" — a assimetria ativo/passivo que o paper explora fica
     mais fraca (o modelo ainda distingue ativo/passivo via os pesos
     próprios de `user_embedding_a` vs. `user_embedding_p`, mas perde o
     sinal estrutural de que uma aresta é "iniciada por" um lado
     específico). Aceito como adaptação necessária dado o formato dos
     seus dados — não é mais tratado como pendência.

  4. IDs numéricos sintéticos (CONFIRMADO — não é mais aproximação):
     tanto `pool.py` (`geek_token2bertid` reconstruído a partir da coluna 0
     do .npy via `str(int(...))`) quanto `model.py`
     (`DPGNN._load_bert`: `geek_id2token[i] -> geek_token2bertid[token] ->
     u_bert_vec[bert_id]`) foram conferidos e o caminho bate exatamente
     com o que este script assume. Como o seu UserID/JobID real pode não
     ser numérico, este script NÃO grava o UserID/JobID original em
     geek.token/job.token — grava ids sintéticos sequenciais ("0", "1", ...)
     e guarda um CSV à parte (geek_id_map.csv / job_id_map.csv) para você
     voltar do id sintético ao seu UserID/JobID real quando precisar.

Uso:
    from meu_loader import DataLoader, Dataset   # ajuste para o nome real do seu módulo
    from export_to_dpgnn import export_dataset

    dl = DataLoader(
        resumes_source="dados/resumes.csv",
        jobs_source="dados/jobs.csv",
        interactions_source="dados/interactions.csv",
    )
    dataset = Dataset(**dl.load_all())
    export_dataset(dataset, out_dir="dpgnn_data/")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── user_add/job_add tratados como relação simétrica por decisão de projeto
# — ver ASSUNÇÃO 3 no docstring do módulo. Não há distinção por tipo de
# interação; toda interação positiva alimenta as duas matrizes igualmente.

# Normaliza variações de texto na coluna Split
SPLIT_MAP: Dict[str, str] = {
    "train": "train", "treino": "train",
    "valid": "valid", "validation": "valid", "val": "valid", "validacao": "valid",
    "test": "test", "teste": "test",
}


def _build_vocab(ids: Iterable[str], token_path: Path, map_path: Path) -> Dict[str, str]:
    """
    Cria o vocabulário exigido pelo PJFPool, usando ids SINTÉTICOS numéricos
    ("0", "1", ...) em vez do UserID/JobID original — necessário porque
    `DPGNN._load_bert` (model.py) reconstrói o id do embedding BERT via
    `geek_id2token[i] -> geek_token2bertid[token] -> u_bert_vec[bert_id]`,
    e `geek_token2bertid` (pool.py) é montado fazendo `str(int(...))` na
    coluna 0 do .npy — o que só funciona se o token em geek.token/job.token
    já for, ele mesmo, uma string numérica (ver ASSUNÇÃO 4, confirmada
    contra model.py e pool.py).

    Escreve:
      - token_path: um id sintético por linha — a ORDEM da linha é o id
        interno (geek_id/job_id) que PJFPool/PJFDataset usam.
      - map_path: CSV (original_id, synthetic_id) para você voltar do
        geek_id/job_id do modelo para o seu UserID/JobID real.

    Retorna {id_original -> id_sintetico}, usado para reescrever as
    interações antes de gravar os arquivos data.*.
    """
    ordered = list(dict.fromkeys(ids))  # remove duplicatas, preserva ordem
    token_path.write_text("\n".join(str(i) for i in range(len(ordered))) + "\n", encoding="utf-8")
    mapping = {raw: str(i) for i, raw in enumerate(ordered)}
    pd.DataFrame(
        {"original_id": ordered, "synthetic_id": [mapping[r] for r in ordered]}
    ).to_csv(map_path, index=False)
    return mapping


def _write_interactions(df: pd.DataFrame, path: Path) -> None:
    """Escreve geek_token \\t job_token \\t label — sem header, como o PJFDataset espera."""
    df[["UserID", "JobID", "label"]].to_csv(path, sep="\t", header=False, index=False)


def export_dataset(
    dataset,
    out_dir: Union[str, Path],
    split_col: str = "Split",
    label_col: str = "label",
    label_map: Optional[Dict[str, int]] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resumes = dataset.resumes.copy()
    jobs = dataset.jobs.copy()
    inter = dataset.interactions.copy()

    # 1) Vocabulário com ids sintéticos — ver ASSUNÇÃO 4 no docstring do módulo.
    geek_map = _build_vocab(resumes["UserID"], out_dir / "geek.token", out_dir / "geek_id_map.csv")
    job_map = _build_vocab(jobs["JobID"], out_dir / "job.token", out_dir / "job_id_map.csv")

    # 2) Descarta interações fora do vocabulário (o PJFPool daria KeyError nelas)
    #    e reescreve UserID/JobID para os ids sintéticos.
    before = len(inter)
    inter = inter[inter["UserID"].isin(geek_map) & inter["JobID"].isin(job_map)].copy()
    dropped = before - len(inter)
    if dropped:
        logger.warning(
            "%d interação(ões) descartada(s): UserID/JobID fora do vocabulário de resumes/jobs.",
            dropped,
        )
    inter["UserID"] = inter["UserID"].map(geek_map)
    inter["JobID"] = inter["JobID"].map(job_map)

    # 3) Split normalizado + label 0/1
    inter["_split"] = inter[split_col].astype(str).str.strip().str.lower().map(SPLIT_MAP)
    unmapped = inter["_split"].isna()
    if unmapped.any():
        logger.warning(
            "%d linha(s) com Split não reconhecido (%s) foram descartadas — "
            "confira SPLIT_MAP.",
            unmapped.sum(), sorted(inter.loc[unmapped, split_col].astype(str).unique()),
        )
        inter = inter[~unmapped]

    if label_map is not None:
        if label_col not in inter.columns:
            raise ValueError(
                f"label_col='{label_col}' não encontrada. "
                f"Disponíveis: {list(inter.columns)}"
            )
        inter["label"] = inter[label_col].map(label_map)
        label_col = "label"

    # Label já vem pronto na fonte (0/1) — ver ASSUNÇÃO 1 (RESOLVIDA) no
    # docstring do módulo. Só valida e converte o tipo.
    if label_col not in inter.columns:
        raise ValueError(
            f"Coluna de label '{label_col}' não encontrada em dataset.interactions. "
            f"Colunas disponíveis: {list(inter.columns)}. Ajuste label_col= ao chamar "
            f"export_dataset, ou confirme que a fonte de interactions inclui essa coluna."
        )
    inter["label"] = pd.to_numeric(inter[label_col], errors="coerce")
    bad_label = inter["label"].isna() | ~inter["label"].isin([0, 1])
    if bad_label.any():
        logger.warning(
            "%d linha(s) com valor de '%s' fora de {0,1} foram descartadas.",
            bad_label.sum(), label_col,
        )
        inter = inter[~bad_label]
    inter["label"] = inter["label"].astype(int)

    train = inter[inter["_split"] == "train"]
    valid = inter[inter["_split"] == "valid"]
    test = inter[inter["_split"] == "test"]

    if train.empty or valid.empty or test.empty:
        logger.warning(
            "Split incompleto (train=%d, valid=%d, test=%d) — confira o "
            "mapeamento de Split antes de treinar.",
            len(train), len(valid), len(test),
        )

    # 4) Arquivos de interação — ver ASSUNÇÃO 2 no docstring do módulo.
    _write_interactions(train, out_dir / "data.train_all")
    _write_interactions(train, out_dir / "data.train_all_add")
    _write_interactions(train, out_dir / "data.train_g")
    _write_interactions(train, out_dir / "data.train_j")
    _write_interactions(valid, out_dir / "data.valid_g")
    _write_interactions(valid, out_dir / "data.valid_j")
    _write_interactions(test, out_dir / "data.test_g")
    _write_interactions(test, out_dir / "data.test_j")

    # 5) user_add / job_add — relação SIMÉTRICA por decisão de projeto (ver
    #    ASSUNÇÃO 3 no docstring do módulo). Toda interação positiva de
    #    treino alimenta as duas matrizes igualmente; não há tentativa de
    #    distinguir quem iniciou a interação.
    positive_train = train[train["label"] == 1]
    user_add = job_add = positive_train
    logger.info(
        "data.user_add/data.job_add gerados como relação simétrica "
        "(%d interações positivas em ambos) — decisão de projeto, ver "
        "ASSUNÇÃO 3.",
        len(positive_train),
    )
    _write_interactions(user_add, out_dir / "data.user_add")
    _write_interactions(job_add, out_dir / "data.job_add")

    logger.info(
        "Exportado para %s | train=%d valid=%d test=%d | %d geeks, %d jobs",
        out_dir, len(train), len(valid), len(test), len(geek_map), len(job_map),
    )


def build_bert_npy(
    df: pd.DataFrame,
    id_col: str,
    text_col: str,
    token_file: Union[str, Path],
    out_path: Union[str, Path],
    id_map_file: Union[str, Path],
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    # sentence-transformers/paraphrase-multilingual-mpnet-base-v2
) -> None:

    from sentence_transformers import SentenceTransformer
    import torch, gc

    token_order = (
        Path(token_file)
        .read_text(encoding="utf-8")
        .splitlines()
    )

    # original_id -> synthetic_id
    id_map = pd.read_csv(id_map_file, dtype=str)

    synthetic_to_original = dict(
        zip(
            id_map["synthetic_id"],
            id_map["original_id"]
        )
    )

    text_by_original_id = dict(
        zip(
            df[id_col].astype(str),
            df[text_col].fillna("").astype(str)
        )
    )

    texts = []

    for synthetic_id in token_order:
        original_id = synthetic_to_original.get(synthetic_id)

        if original_id is None:
            texts.append("")
        else:
            texts.append(
                text_by_original_id.get(original_id, "")
            )

    missing = sum(1 for text in texts if not text.strip())

    if missing:
        logger.warning(
            "%d/%d ids em %s não têm texto correspondente em '%s'",
            missing,
            len(texts),
            Path(token_file).name,
            text_col,
        )

    model = SentenceTransformer(model_name)

    try:
        embeddings = model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        embeddings = np.vstack([
            embeddings,
            np.zeros((1, embeddings.shape[1]))
        ])

        ids_col = np.array(
            [int(tok) for tok in token_order] + [-1]
        ).reshape(-1, 1)

        array = np.hstack([ids_col, embeddings])

        np.save(out_path, array)

        logger.info(
            "Salvo %s | shape=%s",
            out_path,
            array.shape
        )

    finally:
        # Libera o modelo da GPU
        model.cpu()
        del model

        # Libera objetos Python não referenciados
        gc.collect()

        # Libera memória CUDA que está no cache do PyTorch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()