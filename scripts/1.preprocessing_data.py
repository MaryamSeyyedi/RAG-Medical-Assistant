import json
import re
import hashlib
import pandas as pd
from tqdm.auto import tqdm


DATA_PATH = "../data/medical_qa_raw.csv"
CSV_OUTPUT_PATH = "../data/medical_qa_with_id.csv"
JSON_OUTPUT_PATH = "../data/medical_qa_with_id.json"



def clean_text(text: str) -> str:
    
    if pd.isna(text):
        return ""
    text = str(text).replace("\t", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+\?", "?", text)
    text = re.sub(r"\?+", "?", text)
    return text.strip()


def remove_duplicate_q_a(df: pd.DataFrame) -> pd.DataFrame:
    
    print(f"DF initial shape before deduplication: {df.shape}")
    cleaned_df = df.drop_duplicates(subset=["Question"], keep="first").reset_index(drop=True)
    cleaned_df = cleaned_df.drop_duplicates(subset=["Answer"], keep="first").reset_index(drop=True)
    print(f"DF final shape after deduplication: {cleaned_df.shape}")
    return cleaned_df


def generate_document_id(row: pd.Series) -> str:
    
    combined = f"{row['Question']}-{row['Answer']}"
    return hashlib.md5(combined.encode()).hexdigest()[:5]


def save_json(data: list, output_path: str) -> None:
    
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        

def main():
    
    raw_df = pd.read_csv(DATA_PATH)
    df = raw_df.copy()
    
    for column in df.select_dtypes(include=["object"]).columns:
        df.loc[:, column] = df[column].apply(clean_text)
        
    df = remove_duplicate_q_a(df)
    
    df["id"] = df.apply(generate_document_id, axis=1)
    
    df.to_csv(CSV_OUTPUT_PATH, index=False)
    
    documents = [
        {
            "question": row["Question"].strip(),
            "answer": row[["Answer"]].strip(),
            "qtype": row["qtype"].strip(),
            "id": row["id"].strip()
        }
        for _, row in df.iterrows()
    ]
    
    final_data = [
        {
            "document_info": "Medical Q&A Dataset",
            "documents": documents
        }
    ]
    
    save_json(final_data, JSON_OUTPUT_PATH)
    
    
if __name__ == "__main__":
    main()
    
    
    