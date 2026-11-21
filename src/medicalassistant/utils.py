import os
import json
from typing import List, Dict

from src.medicalassistant import config


def load_documents(path: str | None = None) -> List[Dict]:
    
    path = path or config.DATASET_PATH_JSON
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    documents = [document for group in data for document in group.get("documents", [])]
    return documents


def build_prompt(question: str, contexts: List[Dict]) -> str:
    
    context_to_text = "\n\n".join(
        [
            f"question: {context.get('question', '')}\nanswer: {context.get('answer', '')}"
            for context in contexts
        ]
    )
    
    prompt = f"""
You are a professional medical assistant.
Answer the QUESTION using only the CONTEXT provided from verified medical sources.
If the answer is not available in the CONTEXT, say "I'm not sure based on the available information."

QUESTION: {question}

CONTEXT:
{context_to_text}
""".strip()
    return prompt

