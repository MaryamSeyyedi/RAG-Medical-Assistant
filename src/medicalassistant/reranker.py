from typing import List, Dict, Tuple
import numpy as np 
from sentense_transformers import CrossEncoder

from src.medicalassistant import config


_reranker_model = None


def get_reranker():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder(config.RERANKER_MODEL)
    return _reranker_model    
    

def rerank(
    query: str,
    candidates: List[Dict],
    top_k: int = 3
) -> List[Tuple[Dict, float]]:
    
    if not candidates:
        return []
    
    reranker_model = get_reranker()
    pairs = [[query, candidate.get("answer", "") for candidate in candidates]]
    scores = reranker_model.predict(pairs)
    ranked  =sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]