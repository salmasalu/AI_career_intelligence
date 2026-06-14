# AI Career Intelligence & Semantic Job Matcher

Semantic job matching system using SBERT + FAISS + CrossEncoder reranking with LLM-powered career insights.

---

## Overview

A full-stack AI system that matches candidates to jobs based on semantic understanding of skills — not just keyword overlap. Built with a retrieval pipeline that combines dense vector search, hybrid scoring, and cross-encoder reranking, exposed via a FastAPI backend and a Streamlit dashboard.

---

## Features

- **Semantic Matching** — Sentence-BERT encodes skills into dense vectors; FAISS performs approximate nearest neighbour search across 1,069 job listings
- **CrossEncoder Reranking** — Top candidates are reranked using `cross-encoder/ms-marco-MiniLM-L-6-v2` for higher precision
- **Skill Gap Analysis** — Identifies matched and missing skills for every job result
- **LLM Career Insights** — Groq LLaMA 3.1 generates personalised explanations for the top 3 matches
- **Model Evaluation** — Compares TF-IDF baseline vs SBERT + FAISS using Hit@K, MRR, and Recall@K metrics via `/evaluate` endpoint
- **REST API** — FastAPI backend with `/match`, `/evaluate`, `/health` endpoints

---

## Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Search | FAISS (IndexFlatIP) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Groq LLaMA 3.1 via Groq API |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Baseline | TF-IDF (scikit-learn) |
| Dataset | Kaggle Jobs Dataset (1,069 listings) |

---

## Project Structure

```
AI_Career_Intelligence/
├── api.py                  # FastAPI endpoints
├── app.py                  # Streamlit dashboard
├── matcher.py              # SBERT + FAISS + CrossEncoder pipeline
├── embedder.py             # Index builder
├── retriever_tfidf.py      # TF-IDF baseline retriever
├── evaluator.py            # IR metrics: Hit@K, MRR, Recall@K
├── llm_explainer.py        # Groq LLM insight generator
├── failure_analyzer.py     # Error analysis utilities
├── data/                   # Dataset directory
├── requirements.txt
└── .env                    # API keys (not committed)
```

---

## How It Works

```
User Skills Input
      ↓
Sentence-BERT Encoding
      ↓
FAISS Vector Search (Top 50 candidates)
      ↓
Hybrid Scoring (Similarity + Skill Match Ratio - Experience Penalty)
      ↓
CrossEncoder Reranking (Top 20 → Final Top N)
      ↓
LLM Explanation (Groq LLaMA 3.1)
      ↓
Streamlit Dashboard Output
```

---

## Retrieval Pipeline

**Stage 1 — Dense Retrieval**
FAISS searches 1,069 job embeddings using cosine similarity and returns top 50 candidates.

**Stage 2 — Hybrid Scoring**
```
final_score = 0.6 × similarity + 0.3 × skill_match_ratio - 0.1 × experience_penalty
```

**Stage 3 — CrossEncoder Reranking**
Top 20 candidates are reranked using a cross-encoder for precise relevance scoring.

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/salmasalu/AI_career_intelligence
cd AI_career_intelligence
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your Groq API key**
```bash
# Create a .env file
GROQ_API_KEY=your_groq_api_key_here
```

**5. Run the app**
```bash
# Terminal 1 — FastAPI backend
uvicorn api:app --reload

# Terminal 2 — Streamlit frontend
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/match` | Match jobs to skills |
| GET | `/evaluate` | Compare TF-IDF vs SBERT metrics |
| GET | `/` | API status |

---

## Author

**Ummusalma P T**
salmasalu667@gmail.com
