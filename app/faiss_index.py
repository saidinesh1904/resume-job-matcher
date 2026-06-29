import faiss
import numpy as np
import pandas as pd

def build_faiss_index(job_df: pd.DataFrame) -> faiss.Index:
    if job_df.empty:
        raise ValueError("Job DataFrame is empty.")
    dim=job_df["embedding"].iloc[0].shape[0]
    index=faiss.IndexFlatIP(dim)
    matrix=np.vstack(job_df["embedding"].values).astype("float32")
    faiss.normalize_L2(matrix)
    index.add(matrix)
    return index

def query_faiss_index(
    index: faiss.Index,
    resume_embedding: np.ndarray,
    job_df: pd.DataFrame,
    top_n: int=5,
) -> pd.DataFrame:
    query=resume_embedding.reshape(1, -1).astype("float32")
    faiss.normalize_L2(query)
    scores, indices = index.search(query,top_n)
    rows=job_df.iloc[indices[0]].copy()
    rows["match_score"]=np.round(
        scores[0]*100,
        2,
    )
    return rows[
        [
            "job_id",
            "title",
            "company",
            "location",
            "match_score",
        ]
    ].reset_index(drop=True)