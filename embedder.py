import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle
DATA_PATH = "data/job_dataset.csv"
INDEX_PATH = "faiss_index.bin"
EMBEDDINGS_PATH = "job_embeddings.npy"
JOBS_PATH = "jobs_data.pkl"
def build_index():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH).fillna("")
    if df.empty:
        raise ValueError("Dataset is empty!")
    # Combine text for embedding
    df["combined"] = (
        df["Title"].str.strip() + " " +
        df["Skills"].str.strip() + " " +
        df["Responsibilities"].str.strip()
    )
    print("Sample combined text:")
    print(df["combined"].head(2))
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"Embedding {len(df)} jobs...")
    embeddings = model.encode(df["combined"].tolist(), show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    # Save index + embeddings
    faiss.write_index(index, INDEX_PATH)
    np.save(EMBEDDINGS_PATH, embeddings)
    # Save job metadata (IMPORTANT: include Responsibilities)
    jobs = df[[
        "Title",
        "Skills",
        "Responsibilities",
        "ExperienceLevel",
        "YearsOfExperience"
    ]].to_dict(orient="records")
    with open(JOBS_PATH, "wb") as f:
        pickle.dump(jobs, f)
    print(f"Done. Index saved with {index.ntotal} jobs.")
if __name__ == "__main__":
    build_index()