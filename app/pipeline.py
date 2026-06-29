import faiss
import pandas as pd

from app.embedding_pipeline import EmbeddingPipeline
from app.faiss_index import query_faiss_index
from app.similarity_engine import compute_match_score, score_color
from utils.logger import get_logger
from utils.pdf_parser import extract_resume_text
from utils.text_cleaner import clean_text

logger = get_logger(__name__)

def run_full_pipeline(resume_pdf_path: str, jd_text: str,skill_list: list[str],embedder: EmbeddingPipeline,job_df: pd.DataFrame,faiss_index: "faiss.Index", top_n: int = 5) -> dict:
    try:
        raw_resume = extract_resume_text(resume_pdf_path)
        if not raw_resume:
            return {"error": "Could not extract any text from the uploaded PDF. "
                              "If this is a scanned document, OCR is required."}

        clean_resume=clean_text(raw_resume)
        clean_jd=clean_text(jd_text)

        score_info=compute_match_score(clean_resume, clean_jd, embedder,skill_list)
        resume_vec=embedder.encode_text(clean_resume)
        recs=query_faiss_index(faiss_index,resume_vec,job_df,top_n=top_n)

        return {
            "match_score":score_info["match_score"],
            "color":score_color(score_info["match_score"]),
            "missing_skills":score_info["missing_skills"],
            "recommendations":recs.to_dict(orient="records"),
        }
    except Exception as e:
        logger.exception("Pipeline failed")
        return {"error": f"Something went wrong while processing your resume: {e}"}

