import logging
import pandas as pd

class Dataset:

    def __init__(self, resumes, jobs, interactions, name=None):
        self.resumes = resumes
        self.jobs = jobs
        self.interactions = interactions
        self.name = name

    @property
    def train(self) -> pd.DataFrame:
        return self.interactions[self.interactions["Split"].str.lower() == "train"]

    @property
    def test(self) -> pd.DataFrame:
        return self.interactions[self.interactions["Split"].str.lower() == "test"]

    def _check_chronological_split(self) -> None:
        """Avisa se há vazamento temporal: interação de treino com ApplicationDate
        posterior a interações de teste."""
        train, test = self.train, self.test
        if train.empty or test.empty:
            return
        min_test_date = test["ApplicationDate"].min()
        leaked = (train["ApplicationDate"] > min_test_date).sum()
        if leaked:
            logging.warning(
                "Vazamento temporal: %d interação(ões) de treino têm ApplicationDate "
                "posterior à menor data de teste (%s).",
                leaked, min_test_date,
            )


