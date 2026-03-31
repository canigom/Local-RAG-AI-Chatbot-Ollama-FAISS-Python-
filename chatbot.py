import faiss
import numpy as np
import json
import ollama
from sentence_transformers import SentenceTransformer

DB_PATH   = "C:/Users/Dell/Desktop/DB/faiss_db/index.faiss"
DOCS_PATH = "C:/Users/Dell/Desktop/DB/faiss_db/docs.json"
MODEL     = "mistral"
TOP_K     = 3

print("Loading...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
index = faiss.read_index(DB_PATH)
with open(DOCS_PATH, encoding="utf-8") as f:
    docs = json.load(f)  # list of {"text": ..., "url": ...}

print(f"{len(docs)} Dokumente geladen.")
print("=" * 50)
print("  NSW Schulchatbot - Tippe 'exit' zum Beenden.")
print("=" * 50)
print()

while True:
    user = input("Du: ").strip()
    if not user:
        continue
    if user.lower() in ("exit", "quit", "bye"):
        print("Auf Wiedersehen!")
        break

    # FAISS search
    emb = model.encode([user])
    emb = np.array(emb, dtype="float32")
    faiss.normalize_L2(emb)
    scores, indices = index.search(emb, TOP_K)

    # DEBUG
    print("\n[DEBUG]")
    for i, idx in enumerate(indices[0]):
        print(f"  Score {scores[0][i]:.3f}: {docs[idx]['text'][:80]}...")
    print()

    # Build context and collect unique URLs
    context_parts = []
    seen_urls = []
    for i, idx in enumerate(indices[0]):
        doc = docs[idx]
        context_parts.append(f"INFO {i+1}: {doc['text']}")
        url = doc.get("url", "")
        if url and url not in seen_urls:
            seen_urls.append(url)

    context = "\n".join(context_parts)

    prompt = (
        f"Beantworte die Frage NUR mit den folgenden Informationen.\n"
        f"Erfinde NICHTS was nicht in den Informationen steht.\n"
        f"Antworte kurz und direkt auf Deutsch.\n\n"
        f"{context}\n\n"
        f"Frage: {user}\n"
        f"Antwort:"
    )

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )

    answer = response["message"]["content"].strip()

    # Append source links
    if seen_urls:
        links = "\n".join(f"  🔗 {url}" for url in seen_urls)
        answer += f"\n\n📎 Weitere Informationen:\n{links}"

    print(f"Chatbot: {answer}")
    print()