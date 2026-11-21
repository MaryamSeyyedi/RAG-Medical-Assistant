import os
import json
import random
import time
import pandas as pd
from tqdm.auto import tqdm
from dotenv import load_dotenv
from groq import Groq


load_dotenv()


DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b")
OUTPUT_PATH = "./../dataset/search_ground-truth-data.csv"
SAMPLE_SIZE = 50


client = Groq(api_key=GROQ_API_KEY)


def load_documents(json_path: str):
    
    if not os.path.exists(path=json_path):
        raise FileNotFoundError(f"Dataset not found at {json_path}")
    
    with open(json_path, "r") as file:
        raw_docs = json.load(file)
        
    documents = []
    for group in raw_docs:
        if "documents" in group:
            documents.extend(group["document"])
            
    if not documents:
        raise ValueError(f"no documents foundin dataset")
    
    return documents


def generate_questions(doc, model_name: str):
    
    prompt_template = """
You are a helpful and specialized medical assistant emulating a patient.
Your task is to formulate 4 generic, clear, diverse, and natural questions 
that a patient might ask based on a medical FAQ record.
The answer of the question must and should be in medical context 
and the question should be meaningful, complete, and not too short.
If possible, use as few words as possible from the record.

The Medical FAQ Record:

Answer: {answer}
Question: {question}
Qtype: {qtype}

Output only a valid JSON list (no explanations, no code blocks):

["question1", "question2", "question3", "question4"]
""".strip()

    prompt = prompt_template.format(**doc)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


def parse_json(raw_json):
    
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, list) and all(isinstance(field, str) for field in parsed):
            return parsed
    except Exception as e:
        pass
    
    return []

def generate_ground_truth(documents, sample_size: int, output_path: str):
    
    if len(documents) < sample_size:
        raise ValueError(f"dataset has less than {sample_size} douments")
    
    if os.path.exists(output_path):
        print(f"Ground truth file already exists at {output_path}")
        return
    
    sample_documents = random.sample(documents, sample_size)
    
    results = {}
    for doc in tqdm(sample_documents, desc="generating questions"):
        doc_id = doc["id"]
        if doc_id in results:
            continue
        
        for attempt in range(3):
            try:
                json_response = generate_questions(doc, GROQ_MODEL_NAME)
                results[doc_id] = json_response
                break
            except Exception as e:
                print(f"Error for doc_id={doc_id}: {e} (attempt {attempt + 1}/3)")
                time.sleep(random.uniform(3, 6))
        
    
    parsed_results = {doc_id: parse_json(js) for doc_id, js in results.items()}
    doc_index = {doc["id"]: doc for doc in sample_documents}

    final_records = []
    for doc_id, questions in parsed_results.items():
        qtype = doc_index[doc_id]["qtype"]
        for q in questions:
            final_records.append((q, qtype, doc_id))

    df = pd.DataFrame(final_records, columns=["question", "qtype", "document"])
    df.to_csv(output_path, index=False)



def main():
    
    documents = load_documents(json_path=DATA_PATH)
    generate_ground_truth(documents=documents, sample_size=SAMPLE_SIZE, output_path=OUTPUT_PATH)
    
    
if __name__ == "__main__":
    main()
        