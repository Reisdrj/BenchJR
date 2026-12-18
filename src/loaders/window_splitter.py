"""
window_splitter.py

Aplica a estrutura de "windows" da competição CareerBuilder sobre os
DataFrames já carregados (users/resumes, jobs, interactions, window_dates).

Este módulo é agnóstico de como os dados foram lidos — não importa nada de
base_loader.py nem de career_builder_loader.py. Ele só espera DataFrames com
as colunas descritas abaixo. Isso deixa a lógica temporal reutilizável mesmo
se, no futuro, os dados vierem de outro loader.

Regras da competição (ver descrição oficial):

  - Cada window tem um período de treino (9 dias) seguido de um período de
    teste (4 dias). window_dates.tsv dá train_start_date/train_end_date/
    test_end_date por WindowID.

  - apps.tsv (interactions) já vem filtrado pela CareerBuilder: para cada
    window, só contém aplicações feitas por usuários daquela window durante
    o período de TREINO de 9 dias. Não há, nos dados brutos, aplicações do
    período de teste — são o que se precisa prever.

  - users.tsv (resumes) tem uma coluna Split (Train/Test) por WindowID:
    usuários Test são os que fizeram >=5 aplicações no período de teste
    (não observável nos dados — é a definição do rótulo oculto). O split
    já vem pronto na coluna Split; este módulo não o recalcula, só filtra
    por ele.

  - jobs.tsv tem StartDate/EndDate (visibilidade do job no site). Uma vaga
    só pode ter sido aplicada durante a interseção de [StartDate, EndDate]
    com o período de teste da window. Jobs sem essa interseção devem ser
    excluídos do universo de candidatos ao ranquear/avaliar Test users
    daquela window.

Uso típico:

    from window_splitter import WindowSplitter

    splitter = WindowSplitter(
        users=resumes, jobs=jobs, interactions=interactions,
        window_dates=window_dates,
    )

    window = splitter.get_window("3")
    # window.train_users, window.test_users
    # window.train_interactions
    # window.eligible_jobs  -> jobs visíveis em algum momento do período de teste
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


REQUIRED_USER_COLS = {"UserID", "WindowID", "Split"}
REQUIRED_JOB_COLS = {"JobID", "WindowID", "StartDate", "EndDate"}
REQUIRED_INTERACTION_COLS = {"UserID", "JobID", "WindowID"}
REQUIRED_WINDOW_DATE_COLS = {"WindowID", "train_start_date", "train_end_date", "test_end_date"}


@dataclass
class WindowData:
    """Recorte de todas as tabelas para uma única window."""

    window_id: str

    train_users: pd.DataFrame
    test_users: pd.DataFrame

    # Todas as interações da window (o dataset já restringe isso ao
    # período de treino de 9 dias — ver docstring do módulo).
    interactions: pd.DataFrame

    # Jobs desta window cuja janela de visibilidade [StartDate, EndDate]
    # intersecta o período de teste (test_start = train_end_date,
    # test_end = test_end_date). É o universo de candidatos válido para
    # prever/ranquear aplicações de Test users nesta window.
    eligible_jobs: pd.DataFrame

    train_start_date: pd.Timestamp
    train_end_date: pd.Timestamp
    test_end_date: pd.Timestamp

    @property
    def test_period(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """(início, fim) do período de teste: [train_end_date, test_end_date]."""
        return (self.train_end_date, self.test_end_date)


class WindowSplitter:
    """
    Recebe as tabelas normalizadas (users/resumes, jobs, interactions,
    window_dates) e fornece acesso por WindowID, aplicando a regra de
    visibilidade de job para o período de teste.
    """

    def __init__(
        self,
        users: pd.DataFrame,
        jobs: pd.DataFrame,
        interactions: pd.DataFrame,
        window_dates: pd.DataFrame,
    ):
        self._validate_columns(users, REQUIRED_USER_COLS, "users")
        self._validate_columns(jobs, REQUIRED_JOB_COLS, "jobs")
        self._validate_columns(interactions, REQUIRED_INTERACTION_COLS, "interactions")
        self._validate_columns(window_dates, REQUIRED_WINDOW_DATE_COLS, "window_dates")

        self.users = users.copy()
        self.jobs = jobs.copy()
        self.interactions = interactions.copy()
        self.window_dates = window_dates.copy()

        # WindowID como string em todas as tabelas, para join consistente
        # (mesmo tratamento usado em base_loader/career_builder_loader).
        for df in (self.users, self.jobs, self.interactions, self.window_dates):
            df["WindowID"] = df["WindowID"].astype(str).str.strip()

        # Job StartDate/EndDate para datetime, se ainda não estiverem.
        for col in ("StartDate", "EndDate"):
            if not pd.api.types.is_datetime64_any_dtype(self.jobs[col]):
                self.jobs[col] = pd.to_datetime(self.jobs[col], errors="coerce")

        self._window_dates_by_id = self.window_dates.set_index("WindowID")

    @staticmethod
    def _validate_columns(df: pd.DataFrame, required: set, name: str) -> None:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"[WindowSplitter] '{name}' está sem as colunas obrigatórias: "
                f"{sorted(missing)}. Disponíveis: {list(df.columns)}"
            )

    def available_windows(self) -> List[str]:
        return sorted(self._window_dates_by_id.index.tolist())

    def get_window(self, window_id: str) -> WindowData:
        window_id = str(window_id).strip()
        if window_id not in self._window_dates_by_id.index:
            raise KeyError(
                f"WindowID '{window_id}' não encontrado em window_dates. "
                f"Disponíveis: {self.available_windows()}"
            )

        dates_row = self._window_dates_by_id.loc[window_id]
        train_start = dates_row["train_start_date"]
        train_end = dates_row["train_end_date"]
        test_end = dates_row["test_end_date"]

        if pd.isna(train_start) or pd.isna(train_end) or pd.isna(test_end):
            raise ValueError(
                f"[WindowSplitter] Datas incompletas para WindowID '{window_id}' "
                f"em window_dates (train_start={train_start}, "
                f"train_end={train_end}, test_end={test_end})."
            )
        if not (train_start < train_end < test_end):
            raise ValueError(
                f"[WindowSplitter] Datas fora de ordem para WindowID '{window_id}': "
                f"esperado train_start < train_end < test_end, "
                f"recebido {train_start} < {train_end} < {test_end}."
            )

        window_users = self.users[self.users["WindowID"] == window_id]
        train_users = window_users[window_users["Split"].str.lower() == "train"]
        test_users = window_users[window_users["Split"].str.lower() == "test"]

        window_interactions = self.interactions[self.interactions["WindowID"] == window_id]

        window_jobs = self.jobs[self.jobs["WindowID"] == window_id]
        # Visibilidade: job elegível se [StartDate, EndDate] intersecta
        # [train_end, test_end] (o período de teste de 4 dias).
        eligible_mask = (window_jobs["StartDate"] <= test_end) & (
            window_jobs["EndDate"] >= train_end
        )
        eligible_jobs = window_jobs[eligible_mask]

        n_excluded = len(window_jobs) - len(eligible_jobs)
        if n_excluded:
            logger.info(
                "[window %s] %d/%d job(s) excluído(s) por não estarem visíveis "
                "durante o período de teste.",
                window_id, n_excluded, len(window_jobs),
            )

        if train_users.empty:
            logger.warning("[window %s] nenhum train user encontrado.", window_id)
        if test_users.empty:
            logger.warning("[window %s] nenhum test user encontrado.", window_id)
        if eligible_jobs.empty:
            logger.warning(
                "[window %s] nenhum job elegível para o período de teste — "
                "não há candidatos válidos para prever aplicações.", window_id
            )

        return WindowData(
            window_id=window_id,
            train_users=train_users.reset_index(drop=True),
            test_users=test_users.reset_index(drop=True),
            interactions=window_interactions.reset_index(drop=True),
            eligible_jobs=eligible_jobs.reset_index(drop=True),
            train_start_date=train_start,
            train_end_date=train_end,
            test_end_date=test_end,
        )

    def get_all_windows(self) -> Dict[str, WindowData]:
        return {w: self.get_window(w) for w in self.available_windows()}