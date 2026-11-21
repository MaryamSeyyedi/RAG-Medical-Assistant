import os
import json
import pickle
from tqdm.auto import tqdm
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
OUTPUT_DIR = os.path.dirname(DATA_PATH) or "./../dataset"


def load_documents(json_path: str):
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset not found in : {json_path}")
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = [document for group in data for document in group.get("documents", [])]
    return documents


def save_embeddings(vectors, model_name: str, output_dir: str):
    
    base_name = EMBEDDING_MODEL.split("/")[-1]
    pkl_path = os.path.join(OUTPUT_DIR , f"documents-vectors-{base_name}.pkl")
    json_path = os.path.join(OUTPUT_DIR, f"documents-vectors-{base_name}.json")
    
    with open (pkl_path, "wb") as file:
        pickle.dump(vectors, file)
    
    vectors_json = [vector.tolist() for vector in vectors]
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(vectors_json, file)
        
        
def main():
    
    documents = load_documents(json_path=DATA_PATH)
    
    model = SentenceTransformer()
    vectors = []
    for document in tqdm(documents, desc="generating embeddings"):
        question = document.get("question", "")
        answer = document.get("answer", "")
        text_to_encode = f"{question} {answer}".strip()
        encoded_text = model.encode(text_to_encode)
        vectors.append(text_to_encode)
        
    save_embeddings(vectors=vectors, model_name=EMBEDDING_MODEL, output_dir=OUTPUT_DIR)
    

if __name__ == "__main__":
    main()
