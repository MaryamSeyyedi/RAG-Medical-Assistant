from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from src.medicalassistant import config


_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        
    return _embedding_model


def encode_texts(texts: List[str]) -> List[List[float]]:
    
    model = get_embedding_model()
    embedded_vectors = _embedding_model.encode(texts, show_progress_bar=False)
    
    return [vector.tolist() if hasattr(vector, "tolist") else list(map(float, vector)) for vector in embedded_vectors]


def encode_text(text: str) -> List[float]:
    
    return encode_texts([text])[0]
