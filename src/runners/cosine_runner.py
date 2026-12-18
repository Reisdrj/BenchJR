# from __future__ import annotations

# from functools import lru_cache
# from pathlib import Path

# import numpy as np
# import pandas as pd

# from src.data.run_data import RunData
# from src.benchmark.registry import MODEL_REGISTRY
# from runners.base import BaseRunner
# from src.loaders.dataset import Dataset

# import os
# os.environ.setdefault("HF_TOKEN", "TOKEN")

# LLM2VEC_MODEL = "McGill-NLP/LLM2Vec-Meta-Llama-31-8B-Instruct-mntp"
# # Adaptador LoRA supervisionado, empilhado sobre a base (None = só MNTP).
# LLM2VEC_PEFT_MODEL = "McGill-NLP/LLM2Vec-Meta-Llama-31-8B-Instruct-mntp-supervised"
# # O modelo supervisionado foi treinado com instrução na consulta (usuário) e
# # documento (vaga) sem instrução.
# USER_INSTRUCTION = (
#     "Given a candidate's resume, retrieve job postings that match the candidate:"
# )
# JOB_INSTRUCTION = ""


# @lru_cache(maxsize=1)
# def _load_llm2vec(model_name: str, peft_name: str | None, max_length: int):
#     """Carrega o modelo uma vez por processo (~16 GB em bf16).

#     Sem isso, o modelo seria recarregado a cada window.
#     """
#     import torch
#     from llm2vec import LLM2Vec

#     return LLM2Vec.from_pretrained(
#         model_name,
#         peft_model_name_or_path=peft_name,
#         device_map="cuda" if torch.cuda.is_available() else "cpu",
#         torch_dtype=torch.bfloat16,
#         pooling_mode="mean",
#         max_length=max_length,
#     )


# def _encode(
#     model, texts: list[str], batch_size: int, instruction: str = ""
# ) -> np.ndarray:
#     """Embeddings normalizados em L2 (produto escalar == cosseno)."""
#     import torch

#     # Textos repetidos são codificados uma só vez.
#     unique = list(dict.fromkeys(texts))
#     position = {text: i for i, text in enumerate(unique)}
#     inputs = [[instruction, t] for t in unique] if instruction else unique

#     with torch.no_grad():
#         embeddings = model.encode(
#             inputs,
#             batch_size=batch_size,
#             show_progress_bar=True,
#         )

#     matrix = torch.as_tensor(embeddings).float().cpu().numpy()
#     matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
#     return np.ascontiguousarray(matrix[[position[t] for t in texts]], dtype=np.float32)


# @MODEL_REGISTRY.register("cosine")
# class Cosine(BaseRunner):
#     # def prepare(self, data: RunData, output_dir: Path) -> None:
#     #     dataset = Dataset(resumes=data.users, jobs=data.jobs, interactions=data.interactions)
#     #     dataset.to_csv(output_dir / "dataset.csv", index=False)

#     def fit(self, data: RunData, output_dir: Path) -> None:
#         pass

#     def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
#         import faiss

#         model_name = self.params.get("model_name", LLM2VEC_MODEL)
#         peft_name = self.params.get("peft_model_name", LLM2VEC_PEFT_MODEL)
#         user_instruction = self.params.get("user_instruction", USER_INSTRUCTION)
#         job_instruction = self.params.get("job_instruction", JOB_INSTRUCTION)
#         max_length = self.params.get("max_length", 512)
#         batch_size = self.params.get("batch_size", 16)
#         top_k = self.params.get("top_k", 20)

#         test_users = data.test_users.reset_index(drop=True)
#         # data.jobs já vem filtrado pelo executor (vagas elegíveis).
#         jobs = data.jobs.reset_index(drop=True)

#         if test_users.empty or jobs.empty:
#             return pd.DataFrame(columns=["UserID", "JobID", "score"])

#         model = _load_llm2vec(model_name, peft_name, max_length)

#         users_reps = _encode(
#             model,
#             test_users["Description"].fillna("").astype(str).tolist(),
#             batch_size,
#             user_instruction,
#         )
#         jobs_reps = _encode(
#             model,
#             jobs["Description"].fillna("").astype(str).tolist(),
#             batch_size,
#             job_instruction,
#         )

#         # FAISS: indexa vagas e consulta usuários.
#         k = min(top_k, len(jobs))
#         index = faiss.IndexFlatIP(jobs_reps.shape[1])
#         index.add(jobs_reps)
#         similarities, indices = index.search(users_reps, k)

#         # DataFrame[UserID, JobID, score] — formato esperado pelo evaluator.
#         return pd.DataFrame(
#             {
#                 "UserID": np.repeat(test_users["UserID"].to_numpy(), k),
#                 "JobID": jobs["JobID"].to_numpy()[indices.ravel()],
#                 "score": similarities.ravel().astype(float),
#             },
#             columns=["UserID", "JobID", "score"],
#         )

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.run_data import RunData
from src.benchmark.registry import MODEL_REGISTRY
from runners.base import BaseRunner

# Alternativa maior/mais precisa: "sentence-transformers/all-MiniLM-L12-v2".
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# O all-MiniLM trunca em 256 tokens por padrão (limite do modelo: 512 posições,
# mas foi treinado com até 128). Textos longos como currículos são cortados.
MAX_SEQ_LENGTH = 256


@lru_cache(maxsize=1)
def _load_model(model_name: str, max_seq_length: int):
    """Carrega o modelo uma vez por processo (~90 MB), evitando recarga a cada window."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_seq_length
    return model


def _encode(model, texts: list[str], batch_size: int) -> np.ndarray:
    """Embeddings normalizados em L2 (produto escalar == cosseno)."""
    # Textos repetidos são codificados uma só vez.
    unique = list(dict.fromkeys(texts))
    position = {text: i for i, text in enumerate(unique)}

    matrix = model.encode(
        unique,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.ascontiguousarray(matrix[[position[t] for t in texts]], dtype=np.float32)


@MODEL_REGISTRY.register("cosine")
class Cosine(BaseRunner):
    def fit(self, data: RunData, output_dir: Path) -> None:
        pass

    def predict(self, data: RunData, output_dir: Path) -> pd.DataFrame:
        import faiss

        model_name = self.params.get("model_name", MODEL_NAME)
        max_seq_length = self.params.get("max_length", MAX_SEQ_LENGTH)
        batch_size = self.params.get("batch_size", 64)
        top_k = self.params.get("top_k", 20)

        test_users = data.test_users.reset_index(drop=True)
        # data.jobs já vem filtrado pelo executor (vagas elegíveis).
        jobs = data.jobs.reset_index(drop=True)

        if test_users.empty or jobs.empty:
            return pd.DataFrame(columns=["UserID", "JobID", "score"])

        model = _load_model(model_name, max_seq_length)

        # all-MiniLM é simétrico: não usa instrução na consulta nem no documento.
        users_reps = _encode(
            model,
            test_users["Description"].fillna("").astype(str).tolist(),
            batch_size,
        )
        jobs_reps = _encode(
            model,
            jobs["Description"].fillna("").astype(str).tolist(),
            batch_size,
        )

        # FAISS: indexa vagas e consulta usuários.
        k = min(top_k, len(jobs))
        index = faiss.IndexFlatIP(jobs_reps.shape[1])
        index.add(jobs_reps)
        similarities, indices = index.search(users_reps, k)

        # DataFrame[UserID, JobID, score] — formato esperado pelo evaluator.
        return pd.DataFrame(
            {
                "UserID": np.repeat(test_users["UserID"].to_numpy(), k),
                "JobID": jobs["JobID"].to_numpy()[indices.ravel()],
                "score": similarities.ravel().astype(float),
            },
            columns=["UserID", "JobID", "score"],
        )