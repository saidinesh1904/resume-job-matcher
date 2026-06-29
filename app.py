import json

from app.embedding_pipeline import EmbeddingPipeline
from app.faiss_index import build_faiss_index
from app.gradio_app import create_demo, gradio_callback
from app.job_database import generate_job_database
from app.job_recommender import load_and_embed_jobs
from utils.config import DATA_DIR, MODELS_DIR
from utils.logger import get_logger

logger=get_logger(__name__)

with open(DATA_DIR / "skills_taxonomy.json", "r", encoding="utf-8") as f:
    taxonomy=json.load(f)

skill_list=[  ]

for category in taxonomy.values():
    skill_list.extend(category)

embedder=EmbeddingPipeline(cache_folder=MODELS_DIR)
jobs=generate_job_database()

jobs_path=DATA_DIR / "job_database.json"

with open(jobs_path,"w", encoding="utf-8") as f:
    json.dump(jobs, f, indent=2)

logger.info(f"Saved {len(jobs)} job postings.")

job_df=load_and_embed_jobs(jobs_path, embedder)

faiss_index=build_faiss_index(job_df)

def callback(resume_file, jd_text):
    return gradio_callback(
        resume_file,
        jd_text,
        skill_list,
        embedder,
        job_df,
        faiss_index,
    )
demo = create_demo(callback)
demo.launch()