import os
import json
import gc
import time
import pickle
import psutil
import numpy as np
from tqdm.auto import tqdm
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b")
QD_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medical-faq")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSIONALITY", "384"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_BATCH_SIZE=int(os.getenv("QDRANT_BATCH_SIZE","100"))


if not GROQ_API_KEY:
    raise ValueError(f"Please set GROQ_API_KEY in .env file.")


client = Groq(api_key=GROQ_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def load_documents(json_path: str):
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset not found in : {json_path}")
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = [document for group in data for document in group.get("documents", [])]
    return documents


def load_or_generate_embeddings(documents):
    
    vector_file_pickle = f"./../dataset/documents-vectors-{EMBEDDING_MODEL_NAME}.pkl"
    
    if os.path.exists(vector_file_pickle):
        with open(vector_file_pickle, "rb") as file:
            vectors = pickle.load(file)
    else:
        vectors = []
        for doc in tqdm(documents, desc="generating embeddings"):
            text_to_encode = f"{doc.get('question', '')} {doc.get('answer', '')}".strip()
            encoded_text  = embedding_model.encode(text_to_encode)
            vectors.append(encoded_text)
        with open (vector_file_pickle, "wb") as file:
            pickle.dump(vectors, file)
            
    return vectors


def upload_to_qdrant(collection_name, vectors, documents, batch_size):
    
    process = psutil.Process(os.getpid())
    
    for start in tqdm(range(0, len(vectors), batch_size), desc="uploading batches to qdrant"):
        
        end = start + batch_size
        batched_vectors = vectors[start:end]
        batched_docs = documents[start:end]
        
        data = [
            models.PointStruct(
                id=start + i,
                vector = np.array(vec).tolist(),
                payload=doc
            )
            for i, (vec, doc) in enumerate(zip(batched_vectors, batched_docs))
        ]
        
        qdrant.upsert(collection_name=collection_name, points=data)
        gc.collect()
        
        mem = process.memory_info().rss / 1e6
        print(f"Uploaded {end}/{len(vectors)} | Memory: {mem:.2f} MB")
        time.sleep(0.05)
        
    print(f"Embeddings are uploaded to {collection_name} collection in qdrant")
    
    
def ensure_qdrant_collection(qdrant, collection_name, vectors, documents, batch_size):
    
    if qdrant.collection_exists(collection_name):
        count = qdrant.count(collection_name=collection_name).count
        if count > 0:
            print(f"{collection_name} collection already exists in qdrant with {count} points")
            return
        else:
            print(f"{collection_name} collection exists but it's empty. uploading points to it.")
            upload_to_qdrant(collection_name=collection_name, vectors=vectors, documents=documents, batch_size=batch_size)
    else:
        print(f"creating new collection: {collection_name}")
        qdrant.recreate_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM,
                distance=models.Distance.COSINE
            )
        )
        qdrant.create_payload_index(
            collection_name=collection_name,
            field_name="qtype",
            field_schema="keyword"
        )
        print(f"{collection_name} collection created successfully")
        upload_to_qdrant(collection_name=collection_name, vectors=vectors, documents=documents, batch_size=batch_size)
        
        
def build_prompt(query: str, search_results: list) -> str:
    
    context = "\n\n".join(
        [f"question: {doc['question']}\nanswer: {doc['answer']}" for doc in search_results]
    )
    
    prompt_template =  """
You are a helpful medical assistant.
Your job is to answer the QUESTION only based on the provided CONTEXT from medical sources.
If the answer is notavailable in the CONTEXT, just say 'I have no enough information'

QUESTION: {query}

CONTEXT: {context}
""".strip()

    return prompt_template.format(question=query, context=context)


def llm_inference(prompt: str) -> str:
    
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    
    return response.choices[0].message.content.strip()


def vector_search(query, qtype=None, limit=5):
    
    embedded_query = embedding_model.encode(query).tolist()
    query_filter = None
    
    if qtype:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="qtype", match=models.MatchValue(value=qtype))]
        )
    
    results = qdrant.query_points(
        collection_name=QD_COLLECTION_NAME,
        query=embedded_query,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
        
    )
    
    return [point.payload for point in results.points]


def rag(query, qtype):
    
    search_results = vector_search(query=query, qtype=qtype)
    prompt = build_prompt(query=query, search_results=search_results)
    answer = llm_inference(prompt=prompt)
    return answer


def main():
    
    doccuments = load_documents(DATA_PATH)
    vectors = load_or_generate_embeddings(documents=doccuments)
    ensure_qdrant_collection(qdrant=qdrant, collection_name=QD_COLLECTION_NAME, vectors=vectors, documents=doccuments, batch_size=QDRANT_BATCH_SIZE)
    
    query = "what is LCMV?"
    qtype = 'information'
    answer = rag(query, qtype)

    print(f"Query: {query}")
    print(f"Answer: {answer}")
    
    
if __name__ == "__main__":
    main()
        