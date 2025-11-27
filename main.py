import os
import pandas as pd
import sqlite3
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss


# -----------------------------
# File Paths
# -----------------------------
EXCEL_FILE = "descriptions.xlsx"
DB_FILE = "descriptions.db"
MODEL_PATH = "fine_tuned_description_model"
EMBEDDING_FILE = "embeddings.pt"
FAISS_INDEX_FILE = "faiss_index.bin"


# -----------------------------
# Initialize SQLite DB
# -----------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE IF NOT EXISTS descriptions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "text TEXT UNIQUE)"
    )
    conn.commit()
    return conn


# -----------------------------
# Load Excel Data
# -----------------------------
def load_excel_data():
    df = pd.read_excel(EXCEL_FILE)
    return df["IncomingDesc"].dropna().tolist()


# -----------------------------
# FAST Bulk Insert into DB
# -----------------------------
def fast_insert_all(conn, excel_data):
    data = [(text,) for text in excel_data]

    cur = conn.cursor()
    cur.execute("BEGIN")

    cur.executemany(
        "INSERT OR IGNORE INTO descriptions (text) VALUES (?)",
        data
    )

    conn.commit()
    print(f"⚡ Fast Insert Completed. {len(data)} rows processed.")


# -----------------------------
# Load or Create Model
# -----------------------------
def load_model():
    if os.path.exists(MODEL_PATH):
        print("📌 Loading previously fine-tuned model...")
        return SentenceTransformer(MODEL_PATH)

    print("✨ Loading base model for first time...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    model.save(MODEL_PATH)
    return model


# -----------------------------
# Create or Load Embeddings + FAISS Index
# -----------------------------
def build_or_load_index(model, descriptions):
    has_files = os.path.exists(EMBEDDING_FILE) and os.path.exists(FAISS_INDEX_FILE)

    if has_files:
        print("📌 Loading saved embeddings + index...")
        # Allow required globals for numpy loading
        torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])
        embeddings = torch.load(EMBEDDING_FILE, weights_only=False)
        index = faiss.read_index(FAISS_INDEX_FILE)
        return embeddings, index

    print("✨ Creating new embeddings + FAISS index...")

    embeddings = model.encode(descriptions, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    torch.save(embeddings, EMBEDDING_FILE)
    faiss.write_index(index, FAISS_INDEX_FILE)

    return embeddings, index


# -----------------------------
# Find Top 5 Matches
# -----------------------------
def find_top_k_matches(model, index, text, descriptions, k=5):
    vec = model.encode([text], convert_to_numpy=True)
    D, I = index.search(vec, k)

    results = []
    for dist, idx in zip(D[0], I[0]):
        similarity = float(np.exp(-dist))
        results.append((descriptions[idx], similarity))

    return results


# -----------------------------
# Main Script
# -----------------------------
def main():

    print("\n🚀 STARTING SYSTEM...\n")

    conn = init_db()

    # FAST bulk insert
    excel_data = load_excel_data()
    fast_insert_all(conn, excel_data)

    # Load DB data
    cur = conn.cursor()
    cur.execute("SELECT text FROM descriptions")
    descriptions = [row[0] for row in cur.fetchall()]

    print(f"\n📌 Total descriptions in DB: {len(descriptions)}\n")

    # Load model
    model = load_model()

    # Load or create FAISS
    embeddings, index = build_or_load_index(model, descriptions)

    # Example test inputs
    test_inputs = [
        "Analyze several issues pertaining to defense strategy in light of communications with opposing counsel.",
        "plan and prepare case details for file creation",
        "Email communications with Julie Farmer regarding plaintiff's agreement to separate attorney fee portion within settlement agreement as well as updated settlement language."
    ]

    print("🧪 TESTING...\n")

    for text in test_inputs:

        print(f"============================")
        print(f"📝 Input: {text}\n")

        top5 = find_top_k_matches(model, index, text, descriptions, k=5)

        for rank, (result, score) in enumerate(top5, start=1):
            print(f" Top {rank}: {result}  (Similarity: {round(score, 3)})")

        best_match, best_score = top5[0]

        # Insert only if new
        if best_score < 0.70:
            conn.execute(
                "INSERT OR IGNORE INTO descriptions (text) VALUES (?)",
                (text,)
            )
            conn.commit()
            print("\n➕ Added to DB (new entry)")
        else:
            print("\n✔ Not added — similar entry already exists")

        print("")

    conn.close()


if __name__ == "__main__":
    main()
