import os
import json
from tqdm import tqdm
from dotenv import load_dotenv
from groq import Groq
from elasticsearch import Elasticsearch


load_dotenv()

DATA_PATH = os.getenv("DATASET_PATH_JSON", "./../dataset/medical_qa_documents_with_id.json")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME","openai/gpt-oss-20b")
ELASTICSEARCH_URL = os.getenv("ELASTIC_URL","http://localhost:9200")
ELASTICSEARCH_INDEX_NAME = os.getenv("ES_INDEX_NAME", "medical-questions")



if not GROQ_API_KEY:
    raise ValueError(f"Please set 'GROQ_API_KEY' in .env file")


client = Groq(api_key=GROQ_API_KEY)
elasticsearch_client = Elasticsearch([ELASTICSEARCH_URL], request_timeout=30)


def load_documents(json_path: str):
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset not found in : {json_path}")
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = [document for group in data for document in group.get("documents", [])]
    return documents


def build_index(elasticsearch_client, index_name: str, documents: list):
    
    elasticsearch_index_settings = {
        "settings":{
            "number_of_shards": 1,
            "numbe_of_replicas": 0
        },
        "mappings":{
            "properties":{
                "question": {"type": "text"},
                "answer": {"type": "text"},
                "qtype": {"type": "keyword"},
                "id": {"type": "keyword"}
            }
        }
    }
    
    if elasticsearch_client.index.exists(index=index_name):
        num_docs = elasticsearch_client.count(index=index_name)["count"]
        if num_docs > 0:
            print(f"Index '{index_name}' already exists with {num_docs} documents. Skipping indexing.")
            return
        else:
            print(f"Index '{index_name}' exists but contains 0 documents. Indexing now...")
    else:
        print(f"Index '{index_name}' not found. Creating and indexing documents...")
        elasticsearch_client.indices.create(index=index_name, body=elasticsearch_index_settings)
        print(f"Index '{index_name}' created successfully.")


    for document in tqdm(documents, desc=f"Indexing documents into '{index_name}'."):
        elasticsearch_client.index(index=index_name, document=document, id=document["id"])

    elasticsearch_client.cat.shards(index=index_name, v=True)
    
        
def search(
    elasticsearch_client,
    index_name,
    query: str,
    qtype: str,
):
    
    search_query = {
        "size": 5,
        "query": {
            "bool":{
                "must": {
                    "multi_match":{
                        "query": query,
                        "fields":["question^3", "answer", "qtype"],
                        "type": "best_fields"
                    }
                },
                "filter": {"term": {"qtype": qtype}}
            }
        }
    }
    
    response = elasticsearch_client.search(index_name=index_name, body=search_query)
    return [hit["_source"] for hit in response["hits"]["hits"]]

    
    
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


def elasticsearch_rag_pipeline(query: str, qtype: str, index_name: str) -> str:
    
    index_search_results = search(
        index_name=index_name,
        elasticsearch_client=elasticsearch_client,
        qtype=qtype,
        query=query
    )
    prompt = build_prompt(query=query, search_results=index_search_results)
    answer = llm_inference(prompt=prompt)
    return answer


def main():
    
    documents = load_documents(json_path=DATA_PATH)
    build_index(documents=documents, elasticsearch_client=elasticsearch_client, index_name=ELASTICSEARCH_INDEX_NAME)
    
    query = "what is LCMV?"
    qtype = 'information'
    answer = elasticsearch_rag_pipeline(query, qtype, ELASTICSEARCH_INDEX_NAME)

    print(f"Query: {query}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()