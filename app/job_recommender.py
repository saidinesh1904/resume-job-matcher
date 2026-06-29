import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from app.embedding_pipeline import EmbeddingPipeline
from utils.logger import get_logger

logger = get_logger(__name__)

def load_and_embed_jobs(json_path: str,embedder: EmbeddingPipeline) -> pd.DataFrame:
    with open(json_path, "r", encoding="utf-8") as f:
        jobs = json.load(f)
    if not jobs:
        logger.warning("Job database is empty.")
        return pd.DataFrame(
            columns=[
                "job_id",
                "title",
                "company",
                "location",
                "description",
                "embedding",
            ]
        )
    job_df=pd.DataFrame(jobs)
    start_time=time.time()
    embeddings=embedder.encode_batch(job_df["description"].tolist())
    job_df["embedding"]=list(embeddings)
    elapsed=time.time()-start_time
    logger.info(f"Embedded {len(job_df)} jobs in {elapsed:.2f} seconds.")
    return job_df


def recommend_jobs(
    resume_embedding: np.ndarray,
    job_df: pd.DataFrame,
    top_n: int = 5
) -> pd.DataFrame:
    if job_df.empty:
        logger.warning("Job database is empty.")
        return pd.DataFrame()
    job_matrix = np.vstack(job_df["embedding"].values)
    similarity_scores = cosine_similarity(
        resume_embedding.reshape(1, -1),
        job_matrix
    ).flatten()

    recommendations = job_df.copy()
    recommendations["match_score"] = np.round(
        similarity_scores * 100,
        2
    )

    recommendations=recommendations.sort_values(
        by="match_score",
        ascending=False
    )

    return recommendations.head(top_n)[
        [
            "job_id",
            "title",
            "company",
            "location",
            "match_score",
        ]
    ].reset_index(drop=True)