import os
import json
import traceback  # <-- Naya import
from src.ingestion.loader import load_pdf
from src.ingestion.chunker import chunk_text
from src.ingestion.embed_and_index import build_index_from_chunks

PDF_PATH = r"data\raw\PMGSY_Guidelines.pdf"
CHUNKS_JSON_PATH = r"data\chunks\chunks.json"
INDEX_OUTPUT_DIR = r"data\index"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

def run_ingestion():
    try:
        print("=== 1. Extracting Text from PDF ===")
        text = load_pdf(PDF_PATH)
        print(f"Total characters extracted: {len(text)}")
        
        print("\n=== 2. Chunking Text ===")
        chunks = chunk_text(text)
        print(f"Total chunks created: {len(chunks)}")
        
        print("\n=== 3. Saving Chunks to JSON ===")
        os.makedirs(os.path.dirname(CHUNKS_JSON_PATH), exist_ok=True)
        with open(CHUNKS_JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"Chunks saved to {CHUNKS_JSON_PATH}")
        
        print("\n=== 4. Embedding and Indexing ===")
        build_index_from_chunks(
            input_path=CHUNKS_JSON_PATH, 
            output_dir=INDEX_OUTPUT_DIR, 
            model_name=MODEL_NAME
        )
    except Exception as e:
        print("\n❌ CRASH HUA! Error yeh hai:")
        traceback.print_exc()  # <-- Yeh line asli error dikhayegi

if __name__ == "__main__":
    run_ingestion()