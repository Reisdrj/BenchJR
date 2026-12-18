from __future__ import annotations

from pathlib import Path

from src.data.run_data import RunData
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner
from src.loaders.dataset import Dataset
import pandas as pd

@MODEL_REGISTRY.register("careerBERT")
class CareerBERTRunner(BaseRunner):
    # def prepare(self, data: RunData, output_dir: Path) -> None:
    #     dataset = Dataset(resumes=data.users, jobs=data.jobs, interactions=data.interactions)
    #     dataset.to_csv(output_dir / "dataset.csv", index=False)

    def fit(self, data: RunData, output_dir: Path) -> None:
        pass
    
    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        import faiss
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("lwolfrum2/careerbert-jg")

        # Representações dos test users
        test_users = data.test_users.reset_index(drop=True)
        users_reps = model.encode(
            test_users["Description"].fillna("").tolist(),   # ← fillna
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        # Representações das vagas elegíveis (data.jobs já filtrado pelo executor)
        jobs = data.jobs.reset_index(drop=True)
        jobs_reps = model.encode(
            jobs["Description"].fillna("").tolist(),   # ← fillna
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        # FAISS: indexa vagas e consulta usuários
        top_k = self.params.get("top_k", 20)
        index = faiss.IndexFlatIP(jobs_reps.shape[1])
        index.add(jobs_reps.astype("float32"))
        similarities, indices = index.search(users_reps.astype("float32"), top_k)

        # Gera DataFrame[UserID, JobID, score] — formato esperado pelo evaluator
        rows = []
        for user_idx, user_row in test_users.iterrows():
            for rank, job_idx in enumerate(indices[user_idx]):
                rows.append({
                    "UserID": user_row["UserID"],
                    "JobID":  jobs.iloc[job_idx]["JobID"],
                    "score":  float(similarities[user_idx][rank]),
                })

        return pd.DataFrame(rows, columns=["UserID", "JobID", "score"])


