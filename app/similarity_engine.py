import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.embedding_pipeline import EmbeddingPipeline
from utils.skill_extractor import extract_skills

def compute_similarity(vec1: np.ndarray,vec2: np.ndarray) -> float:
    vec1=vec1.reshape(1,-1)
    vec2=vec2.reshape(1,-1)
    return float(cosine_similarity(vec1, vec2)[0][0])

def compute_match_score(resume_text: str, jd_text: str,embedder:EmbeddingPipeline,skill_list: list[str],semantic_weight: float = 0.7) -> dict:
    r_vec=embedder.encode_text(resume_text)
    j_vec=embedder.encode_text(jd_text)

    similarity=compute_similarity(r_vec,j_vec)

    r_skills=extract_skills(resume_text, skill_list)
    j_skills=extract_skills(jd_text, skill_list)

    overlap_ratio=len(r_skills & j_skills)/len(j_skills) if j_skills else 0.0
    blended=semantic_weight*similarity+(1-semantic_weight)*overlap_ratio
    match_score=round(max(0.0, min(1.0, blended)) * 100, 1)

    return {
        "similarity":round(similarity,4),
        "skill_overlap":round(overlap_ratio,4),
        "match_score":match_score,
        "missing_skills":sorted(j_skills-r_skills),
    }


def score_color(match_score: float) -> str:
    if match_score>75:
        return "green"
    elif match_score>=50:
        return "orange"
    return "red"