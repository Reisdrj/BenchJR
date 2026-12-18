import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Schemas ──────────────────────────────────────────────────────────────────
#
# Cada schema é um dict com três campos:
#
#   key      → coluna(s) que identificam cada linha (str ou list[str])
#              linhas com chave nula são descartadas automaticamente
#
#   required → colunas que devem existir na fonte;
#              erro claro se alguma estiver ausente
#
#   defaults → colunas opcionais: criadas com o valor indicado quando a
#              coluna não existe na fonte, e nulos são preenchidos quando
#              o default não é None

RESUME_SCHEMA: Dict[str, Any] = {
    "key":      "UserID",
    "required": ["UserID", "Split"],
    "defaults": {"Description": None},
}

JOB_SCHEMA: Dict[str, Any] = {
    "key":      "JobID",
    "required": ["JobID", "Title", "Description"],
    "defaults": {},
}

INTERACTION_SCHEMA: Dict[str, Any] = {
    "key":      ["UserID", "JobID"],
    "required": ["UserID", "JobID", "Split"],
    "defaults": {"interaction_type": "none"},
}


# ── Leitura de arquivo ────────────────────────────────────────────────────────

def read_file(path: Union[str, Path], **kwargs: Any) -> pd.DataFrame:
    """Lê um arquivo e retorna um DataFrame. Suporta .csv .tsv .xlsx .parquet"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

    readers = {
        ".csv":     lambda: pd.read_csv(path, on_bad_lines="skip", **kwargs),
        ".tsv":     lambda: pd.read_csv(path, sep="\t", on_bad_lines="skip", **kwargs),
        ".xlsx":    lambda: pd.read_excel(path, **kwargs),
        ".parquet": lambda: pd.read_parquet(path, **kwargs),
    }

    ext = path.suffix.lower()
    if ext not in readers:
        raise ValueError(
            f"Formato '{ext}' não suportado. Formatos aceitos: {', '.join(readers)}"
        )
    return readers[ext]()


# ── Normalização ──────────────────────────────────────────────────────────────

def _normalize(
    df: pd.DataFrame,
    schema: Dict[str, Any],
    column_mapping: Optional[Dict[str, str]] = None,
    name: str = "tabela",
) -> pd.DataFrame:
    df = df.copy()

    if column_mapping:
        df = df.rename(columns=column_mapping)

    keys: List[str] = [schema["key"]] if isinstance(schema["key"], str) else schema["key"]
    required: List[str] = schema.get("required", [])
    defaults: Dict[str, Any] = schema.get("defaults", {})

    # Valida colunas obrigatórias
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{name}] Colunas ausentes: {missing}\n"
            f"  Disponíveis: {list(df.columns)}\n"
            f"  Use column_mapping para renomear colunas da fonte."
        )

    # Converte chaves para string e remove espaços
    for col in keys:
        df[col] = df[col].astype(str).str.strip()

    # Descarta linhas com chave vazia ou nula
    null_mask = df[keys].isin(["", "nan", "None"]).any(axis=1) | df[keys].isnull().any(axis=1)
    if null_mask.any():
        logger.warning("[%s] %d linha(s) descartadas por chave nula/vazia.", name, null_mask.sum())
        df = df[~null_mask].reset_index(drop=True)

    # Aplica defaults: cria coluna se ausente, preenche nulos se default != None
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
        elif default is not None:
            df[col] = df[col].fillna(default)

    if name == 'interactions' and 'interaction_type' in df.columns:
        # Preenche nulos com "INTERACTION"
        df['interaction_type'] = df['interaction_type'].fillna("INTERACTION")

        # Pega valores únicos, ordena e cria mapeamento (1, 2, 3, ...)
        unique_types = sorted(df['interaction_type'].dropna().unique())
        type_mapping = {t: str(i + 1) for i, t in enumerate(unique_types)}

        # Aplica o mapeamento
        df['interaction_type'] = df['interaction_type'].map(type_mapping)

        # logger.info(
        #     "[%s] interaction_type mapeado: %s",
        #     name, type_mapping
        # )

    # Reordena: chaves → obrigatórias → defaults → colunas extras da fonte
    canonical = list(dict.fromkeys(keys + required + list(defaults.keys())))
    extras = [c for c in df.columns if c not in canonical]
    df = df[canonical + extras]

    if name == 'resumes':
        str_columns = (
            df.select_dtypes(include="object")
            .columns
            .difference(["UserID", "Split"])
        )
        df["Description"] = (
            df[str_columns]
            .fillna("")
            .astype(str)
            .apply(
                lambda row: "".join(
                    f'{col} = {value}\n '
                    for col, value in row.items()
                    if value.strip()
                ),
                axis=1,
            )
        )

    # logger.info("[%s] %d linhas | %d colunas (extras: %s)", name, len(df), len(df.columns), extras or "—")
    return df


# ── Funções de carregamento ───────────────────────────────────────────────────

def load_resumes(
    source: Union[str, Path, pd.DataFrame],
    column_mapping: Optional[Dict[str, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    df = source if isinstance(source, pd.DataFrame) else read_file(source, **read_kwargs)
    return _normalize(df, RESUME_SCHEMA, column_mapping, name="resumes")


def load_jobs(
    source: Union[str, Path, pd.DataFrame],
    column_mapping: Optional[Dict[str, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    df = source if isinstance(source, pd.DataFrame) else read_file(source, **read_kwargs)
    return _normalize(df, JOB_SCHEMA, column_mapping, name="jobs")


def load_interactions(
    source: Union[str, Path, pd.DataFrame],
    column_mapping: Optional[Dict[str, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    df = source if isinstance(source, pd.DataFrame) else read_file(source, **read_kwargs)
    return _normalize(df, INTERACTION_SCHEMA, column_mapping, name="interactions")


# ── DataLoader ────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Centraliza o carregamento das três tabelas.

    Exemplo:
        dl = DataLoader(
            resumes_source="dados/resumes.csv",
            jobs_source="dados/jobs.parquet",
            interactions_source="dados/interactions.xlsx",
        )
        resumes, jobs, interactions = dl.load_all()

    Para datasets com nomes de coluna diferentes, use column_mapping:
        DataLoader(
            resumes_source="dados/cvs.tsv",
            resumes_column_mapping={"id": "resume_id", "texto": "Description"},
        )
    """

    def __init__(
        self,
        resumes_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        jobs_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        interactions_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        resumes_column_mapping: Optional[Dict[str, str]] = None,
        jobs_column_mapping: Optional[Dict[str, str]] = None,
        interactions_column_mapping: Optional[Dict[str, str]] = None,
    ):
        self.sources = {
            "resumes":      (resumes_source,      resumes_column_mapping),
            "jobs":         (jobs_source,          jobs_column_mapping),
            "interactions": (interactions_source,  interactions_column_mapping),
        }
        self._loaders = {
            "resumes":      load_resumes,
            "jobs":         load_jobs,
            "interactions": load_interactions,
        }

    def load_all(self) -> Dict[str, pd.DataFrame]:
        results = {}
        for name, (source, mapping) in self.sources.items():
            if source is None:
                raise ValueError(f"'{name}_source' não foi configurado.")
            results[name] = self._loaders[name](source, column_mapping=mapping)

        # hooks de pós-processamento
        results["resumes"] = self._post_process_resumes(results["resumes"])
        results["interactions"] = self._post_process_interactions(results["interactions"])

        return results

    def _post_process_resumes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override em subclasses"""
        return df

    def _post_process_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override em subclasses"""
        return df