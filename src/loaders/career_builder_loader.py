"""
CareerBuilder-specific DataLoader

Herda de DataLoader base e adiciona lógica específica:
- Incorpora job titles do arquivo user_history.tsv nas descriptions de resume
- Carrega window_dates.tsv (datas de treino/teste por WindowID), específico
  desta competição — não faz parte do schema genérico do framework.

A lógica de *filtrar* users/jobs/interactions por window (treino vs teste,
janela de 9+4 dias, visibilidade do job) NÃO mora aqui — fica em
window_splitter.py, que é agnóstico de dataset e recebe os DataFrames já
carregados (incluindo window_dates) como entrada.
"""
from pathlib import Path
from typing import Union, Optional, Dict, Any

import pandas as pd

from .base_loader import DataLoader, read_file, logger


# ── Schema de window_dates.tsv ────────────────────────────────────────────────
#
# Colunas conforme a descrição da competição:
#   WindowID           → identifica a window (1..7)
#   train_start_date   → início do período de treino (9 dias)
#   train_end_date     → fim do período de treino / início do período de teste
#   test_end_date      → fim do período de teste (4 dias)
#
# Os nomes exatos de coluna no .tsv original podem variar; use
# window_dates_column_mapping no construtor se precisar renomear.
WINDOW_SCHEMA: Dict[str, Any] = {
    "key":      "WindowID",               # nome pós-rename
    "required": ["WindowID", "train_start_date", "train_end_date", "test_end_date"],  # pós-rename
    "rename": {                            # mapeamento da fonte → canônico
        "Window":                  "WindowID",
        "Train Start":             "train_start_date",
        "Train End / Test Start":  "train_end_date",
        "Test End":                "test_end_date",
    },
    "defaults": {},
}

def load_window_dates(
    source: Union[str, Path, pd.DataFrame],
    column_mapping: Optional[Dict[str, str]] = None,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """
        Carrega e normaliza window_dates.tsv.
    
        Diferente de load_resumes/load_jobs/load_interactions, esta função não
        fica em base_loader.py porque window_dates é específico do CareerBuilder
        — outros datasets do framework não têm essa tabela.
    """
     
    df = source if isinstance(source, pd.DataFrame) else read_file(source, **read_kwargs)
    df = df.copy()

    # 1. Rename declarativo do schema (fonte → canônico)
    if schema_rename := WINDOW_SCHEMA.get("rename"):
        df = df.rename(columns=schema_rename)

    # 2. Rename adicional via parâmetro (sobrescreve se necessário)
    if column_mapping:
        df = df.rename(columns=column_mapping)

    # 3. Validação já contra nomes canônicos
    keys = [WINDOW_SCHEMA["key"]]
    required = WINDOW_SCHEMA["required"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"[window_dates] Colunas ausentes: {missing}\n"
            f"  Disponíveis: {list(df.columns)}\n"
            f"  Use column_mapping para renomear colunas da fonte."
        )

    df["WindowID"] = df["WindowID"].astype(str).str.strip()

    date_cols = ["train_start_date", "train_end_date", "test_end_date"]
    for col in date_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        n_bad = parsed.isna().sum() - df[col].isna().sum()
        if n_bad > 0:
            raise ValueError(
                f"[window_dates] {n_bad} valor(es) em '{col}' não puderam ser "
                f"convertidos para data. Verifique o formato de origem."
            )
        df[col] = parsed

    null_mask = df[keys].isnull().any(axis=1)
    if null_mask.any():
        logger.warning(
            "[window_dates] %d linha(s) descartadas por WindowID nulo.", null_mask.sum()
        )
        df = df[~null_mask].reset_index(drop=True)

    logger.info("[window_dates] %d window(s) carregada(s).", len(df))
    return df


class CareerBuilderDataLoader(DataLoader):
    """
    DataLoader especializado para o dataset CareerBuilder.

    Adiciona:
    - processamento de user_history.tsv ao carregar resumes
    - carregamento opcional de window_dates.tsv

    Exemplo:
        dl = CareerBuilderDataLoader(
            resumes_source="data/resumes.csv",
            jobs_source="data/jobs.csv",
            interactions_source="data/interactions.csv",
            user_history_source="data/user_history.tsv",
            window_dates_source="data/window_dates.tsv",
        )
        data = dl.load_all()
        resumes, jobs, interactions = data["resumes"], data["jobs"], data["interactions"]
        window_dates = data["window_dates"]
    """

    def __init__(
        self,
        resumes_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        jobs_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        interactions_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        user_history_source: Optional[Union[str, Path]] = None,
        window_dates_source: Optional[Union[str, Path, pd.DataFrame]] = None,
        resumes_column_mapping: Optional[Dict[str, str]] = None,
        jobs_column_mapping: Optional[Dict[str, str]] = None,
        interactions_column_mapping: Optional[Dict[str, str]] = None,
        window_dates_column_mapping: Optional[Dict[str, str]] = None,
    ):
        super().__init__(
            resumes_source=resumes_source,
            jobs_source=jobs_source,
            interactions_source=interactions_source,
            resumes_column_mapping=resumes_column_mapping,
            jobs_column_mapping=jobs_column_mapping,
            interactions_column_mapping=interactions_column_mapping,
        )

        self.user_history_source = user_history_source
        self.window_dates_source = window_dates_source
        self.window_dates_column_mapping = window_dates_column_mapping

    def load_all(self) -> Dict[str, pd.DataFrame]:

        results = super().load_all()

        if self.window_dates_source is not None:

            results["window_dates"] = load_window_dates(
                self.window_dates_source,
                column_mapping=self.window_dates_column_mapping,
            )

        return results

    def _post_process_resumes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Processamento customizado de resumes para CareerBuilder.

        1) Cria Description a partir de colunas string (como base)
        2) Enriquece com job titles do user_history.tsv

        Args:
            df: DataFrame de resumes normalizado (já passou por _normalize)

        Returns:
            DataFrame de resumes com Description enriquecida
        """
        # Passo 1: Processamento base (Description a partir de colunas)
        df = super()._post_process_resumes(df)

        # Passo 2: Enriquece com user_history (CareerBuilder específico)
        if self.user_history_source is not None:
            df = self._enrich_with_user_history(df)
        else:
            logger.warning(
                "[CareerBuilderDataLoader] user_history_source não configurado. "
                "Descriptions não serão enriquecidas com job titles."
            )

        return df

    def _enrich_with_user_history(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            # ── Leitura com diagnóstico de linhas descartadas ─────────────────
            df_hist = pd.read_csv(
                self.user_history_source,
                sep="\t",
                on_bad_lines="skip",
            )

            df["UserID"] = df["UserID"].astype(str)
            df_hist["UserID"] = df_hist["UserID"].astype(str)

            if "WindowID" in df_hist.columns:
                # ── Guarda: garante que df também tem WindowID ────────────────
                if "WindowID" not in df.columns:
                    logger.error(
                        "[CareerBuilderDataLoader] user_history tem WindowID mas "
                        "resumes não. Enriquecimento abortado para evitar join incorreto."
                    )
                    return df

                df["WindowID"] = df["WindowID"].astype(str).str.strip()
                df_hist["WindowID"] = df_hist["WindowID"].astype(str).str.strip()

                agg = (
                    df_hist
                    .dropna(subset=["JobTitle"])
                    .astype({"JobTitle": str})
                    .groupby(["UserID", "WindowID"])["JobTitle"]
                    .agg("\n".join)
                    .reset_index()
                    .rename(columns={"JobTitle": "_hist_titles"})
                )
                df = df.merge(agg, on=["UserID", "WindowID"], how="left")

            else:
                agg = (
                    df_hist
                    .dropna(subset=["JobTitle"])
                    .astype({"JobTitle": str})
                    .groupby("UserID")["JobTitle"]
                    .agg("\n".join)
                    .reset_index()
                    .rename(columns={"JobTitle": "_hist_titles"})
                )
                df = df.merge(agg, on="UserID", how="left")

            # ── Só acrescenta o bloco se houver conteúdo ─────────────────────
            has_history = df["_hist_titles"].notna() & (df["_hist_titles"].str.strip() != "")
            df.loc[has_history, "Description"] = (
                df.loc[has_history, "Description"]
                + "\n\n=== Job History ===\n"
                + df.loc[has_history, "_hist_titles"]
            )
            n_enriched = has_history.sum()
            df = df.drop(columns=["_hist_titles"])

        except FileNotFoundError:
            logger.error(
                "[CareerBuilderDataLoader] user_history não encontrado em %s",
                self.user_history_source,
            )
        except KeyError as e:
            logger.error(
                "[CareerBuilderDataLoader] Coluna não encontrada em user_history: %s", e,
            )
        except Exception as e:
            logger.error(
                "[CareerBuilderDataLoader] Erro ao enriquecer com user_history: %s", e,
            )

        return df

    def _post_process_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """CareerBuilder: toda interação presente é uma candidatura positiva."""
        df = super()._post_process_interactions(df)
        df["label"] = 1
        return df