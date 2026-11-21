import os
import time
import json
import random
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from qdrant_client import QdrantClient, models
from groq import Groq
import matplotlib.pyplot as plt
import seaborn as sns



load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROUND_TRUTH_PATH = os.getenv("GROUND_TRUTH_DATA", "./../dataset/search_ground-truth-data.csv")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QD_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "medical-faq")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSIONALITY", "384"))
SAMPLE_SIZE = 2


if not GROQ_API_KEY:
    raise ValueError(f"please set 'GROQ_API_KEY' in .env file.")

groq_client = Groq(api_key=GROQ_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL, timeout=60)
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)



def qdrant_search(qdrant_client, embedding_model, query, qtype=None, limit=2):
    
    embedded_query = embedding_model(query)
    
    query_filter = None
    if qtype:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="qtype", match=models.MatchValue(value=qtype))]
        )
        
    response = qdrant_client.query_points(
        collection_name=QD_COLLECTION_NAME,
        query=embedded_query,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    )
    
    return [point.payload for point in response.points]


def build_prompt(query, search_results):
    
    prompt_template = """
    You are a professional medical assistant.
    Answer the questions only using the CONTEXT provided from medical sources.
    If the answer is not available in the CONTEXT, just say 'I'm not sure based on available Information'.
    
    QUESTION: {question}
    
    CONTEXT: {context}
    
    """.strip()
    
    context = ""
    for doc in search_results:
        context += f"question: {doc['question']}\nanswer: {doc['answer']}\n\n"

    return prompt_template.format(question=query, context=context).strip()
    
    
def llm_inference(prompt, model):
    
    response = QdrantClient.chat_completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    
    
def rag_pipeline(query, qdrant_client, embedding_model, llm_model):
    
    search_results = qdrant_search(
        qdrant_client=qdrant_client,
        embedding_model=embedding_model,
        query=query["question"],
        qtype=query["qtype"]
    )
    prompt = build_prompt(
        query=query["question"],
        search_results=search_results
    )
    return llm_inference(prompt=prompt, model=llm_model)


def compute_similarity(
    embedding_model,
    ground_truth,
    rag_answer
):
    ground_truth_embedding = embedding_model(ground_truth)
    rag_answer_embedding = embedding_model(rag_answer)
    return cosine_similarity(ground_truth_embedding, rag_answer_embedding)


def run_and_evaluate_rag(
    llm_model,
    embedding_model,
    ground_truth_data,
    doc_idx,
    qdrant_client,
    output_file
):
    
    results = {}
    for i, ground_truth_data_record in enumerate(tqdm(ground_truth_data, desc=f"Evaluating {llm_model}")):
        if i in results:
            continue
        try:
            llm_answer = rag_pipeline(
                query=ground_truth_data_record,
                qdrant_client=qdrant_client,
                embedding_model=embedding_model,
                llm_model=llm_model
            )
            doc_id = ground_truth_data_record["document"]
            ground_truth_answer = doc_idx[doc_id]
            
            similarity = compute_similarity(embedding_model, ground_truth_answer, llm_answer)
            
            results[i] = {
                "answer_llm": llm_answer,
                "answer_orig": ground_truth_answer,
                "document": doc_id,
                "question": ground_truth_data_record["question"],
                "qtype": ground_truth_data_record["qtype"],
                "Cosine Similarity": similarity,
            }
                   
        except Exception as e:
            print(f"Error at index {i}: {e}")
        
        time.sleep(10)
        
    df = pd.DataFrame(results).T
    df.to_csv(output_file, index=False) 
    mean_score = float(df["Cosine Similarity"].mean())
    print(f"{llm_model} average cosine similarity: {mean_score:.3f}")
    return df


               
# ==================LLM as Judge======================

prompt1_template = """
You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.
Your task is to analyze the relevance of the generated answer compared to the original answer provided.
Based on the relevance and similarity of the generated answer to the original answer, you will classify
it as "NON_RELEVANT", "PARTLY_RELEVANT", or "RELEVANT".

Here is the data for evaluation:

Original Answer: {answer_orig}
Generated Question: {question}
Generated Answer: {answer_llm}

Please analyze the content and context of the generated answer in relation to the original
answer and provide your evaluation in parsable JSON without using code blocks:

{{
  "Relevance": "NON_RELEVANT" | "PARTLY_RELEVANT" | "RELEVANT",
  "Explanation": "[Provide a brief explanation for your evaluation]"
}}
""".strip()


prompt2_template = """
You are an expert evaluator for a Retrieval-Augmented Generation (RAG) system.
Your task is to analyze the relevance of the generated answer to the given question.
Based on the relevance of the generated answer, you will classify it
as "NON_RELEVANT", "PARTLY_RELEVANT", or "RELEVANT".

Here is the data for evaluation:

Question: {question}
Generated Answer: {answer_llm}

Please analyze the content and context of the generated answer in relation to the question
and provide your evaluation in parsable JSON without using code blocks:

{{
  "Relevance": "NON_RELEVANT" | "PARTLY_RELEVANT" | "RELEVANT",
  "Explanation": "[Provide a brief explanation for your evaluation]"
}}
""".strip()


def llm_judge_evaluation(df_results, template):
    
    results = df_results.to_dict(orient="records")
    
    evaluations = []
    
    for i, record in enumerate(tqdm(results, desc="LLM as a judge")):
        try:
            prompt = template.format(**record)
            evaluation = llm_inference(prompt=prompt, model="openai/gpt-oss-20b")
            evaluations.append(evaluation)
            
        except Exception as e:
            print(f"error at index {i}: {e}")
        time.sleep(10)
        
    parsed_evals = []
    for e in evaluations:
        try:
            parsed = json.load(e)
            parsed_evals.append(parsed)
        except Exception as e:
            continue
        
    df_eval = pd.DataFrame(parsed_evals)
    print(df_eval["Relevance"].value_counts())
    return df_eval



def main():
    
    with open(DATA_PATH, "r") as file:
        raw_data = json.load(file)
    documents = raw_data[0]["documents"]
    doc_idx = {document["id"]: document for document in documents}
    
    ground_truth_df = pd.read_csv(GROUND_TRUTH_PATH)
    ground_truth = ground_truth_df.to_dict(orient="records")
    ground_truth_samples = random.sample(ground_truth, SAMPLE_SIZE)
    
    df_20b = run_and_evaluate_rag("openai/gpt-oss-20b", embedding_model, ground_truth_samples, doc_idx, qdrant_client, "rag_eval_results_20b.csv")
    df_120b = run_and_evaluate_rag("openai/gpt-oss-120b",embedding_model, ground_truth_samples, doc_idx, qdrant_client, "rag_eval_results_120b.csv")
    df_70b = run_and_evaluate_rag("llama-3.3-70b-versatile", embedding_model, ground_truth_samples, doc_idx, qdrant_client, "rag_eval_results_llama70b.csv")

    
    
    print("--- LLM-as-a-Judge: Comparing Generated vs Original Answers ---")
    df_eval_1 = llm_judge_evaluation(df_20b, prompt1_template)

    print("--- LLM-as-a-Judge: Question-Answer Relevance ---")
    df_eval_2 = llm_judge_evaluation(df_20b, prompt2_template)