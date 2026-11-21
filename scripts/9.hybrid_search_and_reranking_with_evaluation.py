import os
import json
import uuid
import time
import gc
import pickle
from typing import List, Dict, Tuple, Callable
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
# from qdrant_client import QdrantClient, models
from qdrant_client.http import models
from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()


DATASET_PATH_JSON = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROUND_TRUTH_CSV = os.getenv("GROUND_TRUTH_PATH", "./../dataset/search_ground-truth-data.csv")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSIONALITY", "384"))

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
SPARSE_COLLECTION = os.getenv("QDRANT_SPARSE_COLLECTION", "medical-faq-sparse")
HYBRID_COLLECTION = os.getenv("QDRANT_HYBRID_COLLECTION", "medical-faq-sparse-and-dense")
BATCH_SIZE = int(os.getenv("QDRANT_BATCH_SIZE", "200"))
EMBEDDINGS_PKL = os.getenv(
    "EMBEDDINGS_PKL",
    f"./../dataset/documents-vectors-{EMBEDDING_MODEL_NAME}.pkl"
)

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")



embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
qdrant_client = QdrantClient(url=QdrantClient, timeout=60)
reranker_model = CrossEncoder(RERANKER_MODEL)


def load_documents(json_path: str) -> List[Dict]:
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset not found in {json_path}")
    
    with open(json_path, "r", encoding="utf-8") as file:
        raw_docs = json.load(file)
        
    documents = [doc for group in raw_docs for doc in group.get("documents", [])]
    return documents


def create_qdrant_bm25_collection(collection_name: str):
    
    if qdrant_client.collection_exists(collection_name):
        count = qdrant_client.count(collection_name=collection_name).count
        print(f"{collection_name} sparse collection exists with {count} points")
        return
    
    print(f"creating new BM25 qdrant collection:")
    qdrant_client.create_collection(
        collection_name=collection_name,
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        }
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="qtype",
        field_schema="keyword"
    )
    print(f"{collection_name} sparse collection created")
    

def create_qdrant_hybrid_collection(collection_name: str, embedding_dim: int):
    
    if qdrant_client.collection_exists(collection_name):
        count = qdrant_client.count(collection_name=collection_name).count
        print(f"{collection_name} hybrid collection exists with {count} points")
        return
    
    print(f"creating new hybrid qdrant collection:")
    qdrant_client.recreate_collection(
        collection_name=collection_name,
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
        vectors_config={
            "dense-vector": models.VectorParams(size=embedding_dim, distance=models.Distance.COSINE)
        }
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="qtype",
        field_schema="keyword"
    )
    print(f"{collection_name} hybrid collection created")
    
    
def build_point(doc: Dict, dense_vector: np.ndarray = None) -> models.PointStruct:
    
    payload = {
        "question": doc.get("question", ""),
        "answer": doc.get("answer", ""),
        "qtype": doc.get("qtype", ""),
        "id": doc.get("id")
    }
    
    vector = {}
    vector["bm25"] = models.Document(
        text=doc.get("answer", ""),
        model="Qdrant/bm25"
    )
    if dense_vector is not None:
        vector["dense-vector"] = dense_vector.tolist()
        
    return models.PointStruct(id=uuid.uuid4().hex,
                              vector=vector,
                              payload=payload)
    

def batch_upsert_points(collection_name: str, points: List[models.PointStruct], batch_size: int = BATCH_SIZE):
    
    for i in tqdm(range(0, len(points), batch_size), desc=f"uploading batches to {collection_name}"):
        batch = points[i: i+batch_size]
        qdrant_client.upsert(collection_name=collection_name, points=batch)
        gc.collect()
        time.sleep(0.01)
        

def ingest_sparse(documents: List[Dict], collection_name: str):
    
    create_qdrant_bm25_collection(collection_name=collection_name)
    count = qdrant_client.count(collection_name=collection_name).count
    if count > 0:
        print(f"skipping sparse ingestion. collection '{collection_name}' already exists.")
        return
    
    points = []
    for document in documents:
        point = models.PointStruct(
            id=uuid.uuid4().hex,
            vector={
                "bm25": models.Document(
                    text=document.get("answer", ""),
                    model="Qdrant/bm25",
                )
            },
            payload={
                "answer": document.get("answer", ""),
                "question": document.get("question", ""),
                "qtype": document.get("qtype", ""),
                "id": document.get("id")
            }
        )
        points.append(point)
    batch_upsert_points(collection_name, points)
    
    
def ingest_hybrid(documents: List[Dict], collection_name: str, embedding_model: SentenceTransformer, embeddings_pkl: str = EMBEDDINGS_PKL):
    
    create_qdrant_hybrid_collection(collection_name=collection_name, embedding_dim=EMBEDDING_DIM)
    count = qdrant_client.count(collection_name=collection_name).count
    if count > 0:
        print(f"skilling hybrid ingestion . collection '{collection_name}' already exists.")
        return
    
    if os.path.exists(embeddings_pkl):
        print(f"loading embeddings from {embeddings_pkl}")
        with open(embeddings_pkl, "rb") as f:
            embedding_vectors = pickle.load(f)

    else:
        print(f"creating embeddings:")
        embedding_vectors = []
        for document in tqdm(documents, desc="generating embeddings"):
            text = f"{document.get('question', '')} {document.get('answer', '')}".strip()
            embedding_vectors.append(embedding_model.encode(text))
        
        with open(embeddings_pkl, "wb") as file:
            pickle.dump(embedding_vectors, file)
        print(f"embeddings saved in {embeddings_pkl}")
        
    if len(documents) != len(embedding_vectors):
        raise ValueError(f"documents length does not match embedding vectors length")
    
    points = []
    for i, document in enumerate(documents):
        dense_vector = embedding_vectors[i]
        point = models.PointStruct(
            vector={
                "dense-vector": dense_vector.tolist(),
                "bm25": models.Document(text=document.get("answer", ""), model="Qdrant/bm21")
            },
            payload={
                "answer": document.get("answer", ""),
                "question": document.get("question", ""),
                "qtype": document.get("qtype", ""),
                "id": document.get("id")
            }
        )
        points.append(point)
    batch_upsert_points(collection_name, points)
    

def bm25_search(query: str, collection_name: str, limit: int = 4) -> List[models.ScoredPoint]:
    
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=models.Document(text=query, model="Qdrant/bm25"),
        using="bm25",
        limit=limit,
        with_payload=True
    )
    return results.points


def multi_stage_search(query: str, collection_name: str, embedding_model: SentenceTransformer, limit: int = 1) -> List[models.ScoredPoint]:
    
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=models.Document(text=query, model="Qdrant/bm25"),
        using="bm25",
        limit=limit,
        with_payload=True,
        prefetch=[
            models.Prefetch(
                query=embedding_model.encode([query])[0].tolist(),
                using="dense-vector",
                limit=limit*10
            )
        ]
    )
    return results.points


def rrf_search(query: str, collection_name: str, embedding_model: SentenceTransformer, limit: int = 4) -> List[models.ScoredPoint]:
    
    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        with_payload=True,
        prefetch=[
            models.Prefetch(
                query=embedding_model.encode([query])[0].tolist(),
                using="dense-vector",
                limit=limit*10
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25",
                limit=limit*5
            )
        ]
    )
    return results.points


def rerank_results(query: str, results: List[models.ScoredPoint], top_k: int=5) -> List[Tuple[Dict, float]]:
    
    candidate_payloads = [result.payload for result in results]
    pairs = [(query, candidate_payload["answer"]) for candidate_payload in candidate_payloads]
    scores = reranker_model.predict(pairs)
    reranked = sorted(zip(candidate_payloads, scores), key= lambda x: x[1], reverse=True)
    return reranked[:top_k]


def compute_recall(total_relevance: List[List[bool]]) -> float:
    
    count = 0
    for line in total_relevance:
        if True in line:
            count += 1
    
    return count / len(total_relevance)


def compute_mrr(total_relevance: List[List[bool]]) -> float:
    
    total_score = 0
    for line in total_relevance:
        for rank in range(len(line)):
            if line[rank] == True:
                total_score = (total_score + 1) / (rank + 1)
                
    return total_score / len(total_relevance)


def evaluate_rrf(
    ground_truth: List[Dict],
    search_fn: Callable[[str], List[models.ScoredPoint]]      
) -> Dict[str, float]:
    
    total_relevance = []
    for q in tqdm(ground_truth, desc="Evaluating RRF"):
        doc_id = q["document"]
        results = search_fn(q["question"])
        payloads = [result.payload for result in results]
        relevence = [payload["id"] == doc_id for payload in payloads]
        total_relevance.append(relevence)
    
    return {
        "recall": compute_recall(total_relevance=total_relevance),
        "mrr": compute_mrr(total_relevance=total_relevance)
    }
    
  
def evaluate_rerank(
    ground_truth: List[Dict],
    hybrid_search_fn: Callable[[str], List[models.ScoredPoint]],
    rerank_fn: Callable[[str, List[models.ScoredPoint], int], List[Tuple[Dict, float]]],
    top_k: int          
) -> Dict[str, float]:
    
    total_relevance = []
    for q in tqdm(ground_truth, desc="evaluating rerank"):
        query = q["question"]
        doc_id = q["document"]
        hybrid_results = hybrid_search_fn(query)
        reranked = rerank_fn(query, hybrid_results, top_k)
        payloads = [payload for payload, _ in reranked]
        relevance = [payload["id"] == doc_id for payload in payloads]
        total_relevance.append(relevance)
    
    return {
        "recall": compute_recall(total_relevance=total_relevance),
        "mrr": compute_recall(total_relevance=total_relevance)
    }
    
    
    
        
def main():
    
    documents = load_documents(json_path=DATASET_PATH_JSON)
    
    ingest_sparse(documents=documents, collection_name=SPARSE_COLLECTION)
    ingest_hybrid(documents=documents, collection_name=HYBRID_COLLECTION, embedding_model=embedding_model, embeddings_pkl=EMBEDDINGS_PKL)
    
    if not os.path.exists(GROUND_TRUTH_CSV):
        raise FileNotFoundError(f"ground truth csv not found in {GROUND_TRUTH_CSV}")
    
    ground_truth_csv = pd.read_csv(GROUND_TRUTH_CSV)
    ground_truth_dict = ground_truth_csv.to_dict(orient="records")
    
    rrf_metrics = evaluate_rrf(ground_truth_dict, lambda q: rrf_search(q, HYBRID_COLLECTION, embedding_model, limit=5))
    print("RRF metrics:", rrf_metrics)  
    
    rerank_metrics = evaluate_rerank(
        ground_truth=ground_truth_dict,
        hybrid_search_fn=lambda q: rrf_search(q, HYBRID_COLLECTION, embedding_model, limit=10),
        rerank_fn=lambda query, results, top_k=3: rerank_results(query, results, top_k=3),
        top_k=3
    )
    print("Rerank metrics (top 3):", rerank_metrics)
    
    

if __name__ == "__main__":
    main()
    
    
             