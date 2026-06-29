import time

import numpy as np
from sentence_transformers import SentenceTransformer

from utils.logger import get_logger

logger = get_logger(__name__)

class EmbeddingPipeline:
    _model = None
    def __init__(self, model_name: str="all-MiniLM-L6-v2", cache_folder: str | None=None):
        self.model_name=model_name
        self.cache_folder=cache_folder

    @property
    def model(self) -> SentenceTransformer:
        if EmbeddingPipeline._model is None:
            logger.info(f"Loading Sentence Transformer model '{self.model_name}' (one-time)...")
            t0=time.time()
            EmbeddingPipeline._model=SentenceTransformer(self.model_name,cache_folder=self.cache_folder)
            logger.info(f"Model loaded in {time.time() - t0:.2f}s")
        return EmbeddingPipeline._model

    def encode_text(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            logger.warning("encode_text called with empty string; returning a zero vector.")
            return np.zeros((1, self.model.get_sentence_embedding_dimension()))
        vec=self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return vec

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        texts=[t if t and t.strip() else " " for t in texts]
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)


