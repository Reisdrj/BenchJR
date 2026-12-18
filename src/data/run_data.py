from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.loaders.window_splitter import WindowData


@dataclass
class RunData:
    users: pd.DataFrame
    jobs: pd.DataFrame
    train_interactions: pd.DataFrame
    train_users: Optional[pd.DataFrame] = None
    test_users: Optional[pd.DataFrame] = None
    test_interactions: Optional[pd.DataFrame] = None
    train_jobs: Optional[pd.DataFrame] = None

    def __post_init__(self) -> None:
        if self.train_users is None:
            self.train_users = self.users
        if self.test_users is None:
            self.test_users = self.users
        if self.train_jobs is None:
            # Single-run datasets have one shared item universe unless their
            # caller provides a period-specific training universe.
            self.train_jobs = self.jobs

        if self.test_interactions is not None:
            self.interactions = pd.concat(
                [self.train_interactions, self.test_interactions],
                ignore_index=True,
            )
        else:
            self.interactions = self.train_interactions

    @classmethod
    def from_window(cls, window: WindowData) -> RunData:
        split = window.interactions["Split"].astype(str).str.strip().str.lower()

        train_interactions = window.interactions.loc[split == "train"].reset_index(drop=True)
        test_interactions = window.interactions.loc[split == "test"].reset_index(drop=True)

        users = pd.concat(
            [window.train_users, window.test_users],
            ignore_index=True,
        )

        return cls(
            users=users,
            jobs=window.eligible_jobs,
            train_interactions=train_interactions,
            train_users=window.train_users,
            test_users=window.test_users,
            test_interactions=test_interactions,
            train_jobs=(
                window.train_eligible_jobs
                if window.train_eligible_jobs is not None
                else window.eligible_jobs
            ),
        )
