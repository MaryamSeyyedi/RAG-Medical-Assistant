import os
import json
import minsearch
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME","openai/gpt-oss-20b")


if not GROQ_API_KEY:
    raise ValueError(f"Please set 'GROQ_API_KEY' in .env file")


client = Qroq(api_key=GROQ_API_KEY)


def load_documents(json_path: str):
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset not found in : {json_path}")
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = [document for group in data for document in group.get("documents", [])]
    return documents


def build_index(documents):
    
    index = minsearch.Index(
        text_fields=["question", "answer"],
        keyword_fields=["qtype"]
    )
    index.fit(documents)
    return index


def search(
    index,
    query: str,
    qtype_filter: str = "information",
    top_k: int = 5
):
    
    boost = {"question": 3.0}
    return index.search(
        query=query,
        filter_dict={"qtype": qtype_filter},
        boost_dict=boost,
        num_results=top_k
    )
    
    
def build_prompt(query: str, search_results: list) -> str:
    
    context = "\n\n".join(
        [f"question: {doc['question']}\nanswer: {doc['answer']}" for doc in search_results]
    )
    
    return f"""
You are a helpful medical assistant.
Your job is to answer the QUESTION only based on the provided CONTEXT from medical sources.
If the answer is notavailable in the CONTEXT, just say 'I have no enough information'

QUESTION: {query}

CONTEXT: {context}
""".strip()


def llm_inference(prompt: str) -> str:
    
    response = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    
    return response.choices[0].message.content.strip()


def rag_pipeline(query: str, qtype: str, index):
    
    index_search_results = search(
        index=index,
        query=query,
        qtype_filter=qtype,
    )
    prompt = build_prompt(query=query, search_results=index_search_results)
    answer = llm_inference(prompt=prompt)
    return answer


def main():
    
    documents = load_documents(json_path=DATA_PATH)
    index = build_index(documents=documents)
    
    query = "what is LCMV?"
    qtype = 'information'
    answer = rag_pipeline(query, qtype, index)

    print(f"Query: {query}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
