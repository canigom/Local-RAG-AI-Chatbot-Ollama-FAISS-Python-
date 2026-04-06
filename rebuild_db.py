import faiss
import numpy as np
import json
import os
from sentence_transformers import SentenceTransformer

DB_DIR    = "C:/Users/Dell/Desktop/DB/faiss_db"
DB_FILE   = DB_DIR + "/index.faiss"
DOCS_FILE = DB_DIR + "/docs.json"

RAW_DATA = [
    # Oeffnungszeiten
    {"text_to_embed": "info here", "metadata": {"url": "put url here"}},
    {"text_to_embed": "same here with above",

  
]

print("Loading embedding model...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [item["text_to_embed"] for item in RAW_DATA]

print(f"Embedding {len(texts)} documents...")
embeddings = embed_model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings, dtype="float32")
faiss.normalize_L2(embeddings)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

os.makedirs(DB_DIR, exist_ok=True)
faiss.write_index(index, DB_FILE)

# Save as list of {text, url}
docs = [
    {
        "text": item["text_to_embed"],
        "url":  item["metadata"].get("url", "")
    }
    for item in RAW_DATA
]

with open(DOCS_FILE, "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False, indent=2)

print(f"Done! {len(docs)} documents saved.")
