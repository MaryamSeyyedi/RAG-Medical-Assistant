from typing import List, Dict, Optional
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.medicalassistant import config, embeddings


_qdrant_client = None
_embedding_model = None


def get_qdrant_client() -> QdrantClient:
    
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(url=config.QDRANT_URL, timeout=60)
        
    return _qdrant_client


def rrf_hybrid_search(
    query: str,
    qtype: Optional[str] = None,
    limit: int = 5
) -> List[models.ScoredPoint]:
    
    qdrnt_client = get_qdrant_client()
    embedding_model = embeddings.get_embedding_model()
    
    embedded_query = embedding_model.encode([query])[0].tolist()
    
    query_filter = None
    if qtype:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="qtype",
                    match=models.MatchValue(value=qtype)
                )
            ]
        )
        
        
    dense_prefetch = models.Prefetch(
        query=embedded_query,
        using="dense-vector",
        limit=limit*10
    )
    sparse_prefetch = models.Prefetch(
        query=models.Document(
            text=query,
            model="Qdrant/bm25"
        ),
        using="bm25",
        limit=limit*5
    )
    
    response = qdrnt_client.query_points(
        collection_name=config.HYBRID_COLLECTION,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        query_filter=query_filter,
        with_payload=True,
        prefetch=[dense_prefetch, sparse_prefetch]
    )
    return response.points


def get_payloads_from_points(points: List[models.ScoredPoint]) -> List[Dict]:
    
    return [point.payload for point in points]