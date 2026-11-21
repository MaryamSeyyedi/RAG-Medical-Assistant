import os
import json
import pandas as pd
from dotenv import load_dotenv 
import minsearch
from tqdm.auto import tqdm
from elasticsearch import Elasticsearch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROUND_TRUTH_PATH = os.getenv("GROUND_TRUTH_DATA", "./../dataset/search_ground-truth-data.csv")
ELASTIC_URL = os.getenv("ELASTIC_URL","http://localhost:9200")
ELASTICSEARCH_TIMEOUT = 60
ELASTICSEARCH_INDEX_NAME = os.getenv("ES_INDEX_NAME", "medical-questions")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QD_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medical-faq")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSIONALITY", "384"))


elasticsearch_client = Elasticsearch([ELASTIC_URL], request_timeout=ELASTICSEARCH_TIMEOUT)
qdrant_client = QdrantClient(url=QDRANT_URL, timeout=60)
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)



def load_documents(path):
    
    with open(path, "rt") as file:
        raw_docs = json.load(file)
    
    documents = []
    for group in raw_docs:
        if "documents" in group:
            documents.extend(group["documents"])
    return documents


def load_ground_truth(path):
    
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def compute_recall(total_relevance):
    
    count = sum(True in line for line in total_relevance)
    recall = count / total_relevance if total_relevance else 0.0
    return recall


def compute_mmr(total_relevance):
    
    score = 0.0
    for line in total_relevance:
        for rank, rel in enumerate(line):
            if rel:
                score += 1 / (rank + 1)
    
    mmr = score / len(total_relevance) if total_relevance else 0.0
    return mmr


def elasticsearch_search(client, query, qtype):
    
    search_query = {
        "size": 5,
        "query": {
            "bool": {
                "must": {
                    "multi_match": {
                        "query": query,
                        "fields": ["question^3", "answer", "qtype"],
                        "type": "best_fields"
                    }
                },
                "filter": {
                    "term": {"qtype": qtype}
                }
            }
        }
    }
    
    response = client.search(index=ELASTICSEARCH_INDEX_NAME, body=search_query)
    return [hit["source"] for hit in response["hits"]["hits"]]
    
    
   
def qdrant_search(client, query, qtype=None, limit=5):
    
    embedded_query = embedding_model.encode(query).tolist()
    
    query_filter = None
    if qtype:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="qtype", match=models.MatchValue(value=qtype))]
        )
    
    response = client.query_points(
        collection_name=QD_COLLECTION_NAME,
        query=embedded_query,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    )
    
    return [point.payload for point in response.points]
    


def build_minsearch_index(documents):
    
    index = minsearch.Index(
        text_fields=["question", "answer"],
        keyword_fields=["qtype", "id"]
    )
    index.fit(documents)
    return index
    

def minsearch_search(index, query, qtype):
    
    boost = {"question": 3.0}
    response = index.search(
        query=query,
        filter_dict={"qtype": qtype},
        boost_dict=boost,
        num_results=5
    )
    return response

    
    
def evaluate_search(ground_truth, search_function, desc='Evaluationg Search'):
    
    total_relevance = []
    for q in tqdm(ground_truth, desc=desc):
        doc_id = q['document']
        results = search_function(q)
        relevance = [result["id"] == doc_id for result in results]
        total_relevance.append(relevance)
        
    return {
        "recall": compute_recall(total_relevance),
        "mmr": compute_mmr(total_relevance)
    }
    
       
    
def main():
    
    documents = load_documents(DATA_PATH)
    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
    
    
    elasticsearch_metrics = evaluate_search(
        ground_truth=ground_truth,
        search_function= lambda q: elasticsearch_search(elasticsearch_client, q['question'], q['qtype']), 
        desc='Evaluating Elastic Search'
    )
    
    qdrant_metrics = evaluate_search(
        ground_truth=ground_truth,
        search_function=lambda q: qdrant_search(qdrant_client, q['question'], q[type]),
        desc='Evaluating Qdrant Search'
    )
    
    minsearch_index = build_minsearch_index(documents=documents)
    minsearch_metrics = evaluate_search(
            ground_truth=ground_truth,
            search_function=lambda q: minsearch_search(minsearch_index, q['question'], q[type]),
            desc='Evaluating Minsearch Search'
        )
    
    print(f"Elasticsearch -> Hit Rate: {elasticsearch_metrics['hit_rate']:.4f}, MRR: {elasticsearch_metrics['mrr']:.4f}")
    print(f"Qdrant_VectorSearch -> Hit Rate: {qdrant_metrics['hit_rate']:.4f}, MRR: {qdrant_metrics['mrr']:.4f}")
    print(f"MinSearch     -> Hit Rate: {minsearch_metrics['hit_rate']:.4f}, MRR: {minsearch_metrics['mrr']:.4f}")

    
     
    
if __name__ == "__main__":
    main()
                
    

