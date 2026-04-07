import numpy as np
import os
import faiss
import pickle
import re
from sentence_transformers import SentenceTransformer

INDEX_PATH = "faiss_index.bin"
JOBS_PATH = "jobs_data.pkl"

if not os.path.exists(INDEX_PATH) or not os.path.exists(JOBS_PATH):
    from embedder import build_index
    print("Index not found. Building...")
    build_index()

# Load once
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(INDEX_PATH)

with open(JOBS_PATH, "rb") as f:
    jobs = pickle.load(f)


def clean_skills(skill_str: str) -> set:
    """Parse skills into clean normalized set."""
    skills = re.split(r"[;,/]", skill_str.lower())
    return {s.strip() for s in skills if len(s.strip()) > 1}


def skill_gap(user_skills: str, job_skills: str) -> dict:
    user_set = clean_skills(user_skills)
    job_set = clean_skills(job_skills)

    matched = user_set & job_set
    missing = job_set - user_set

    return {
        "matched": sorted(list(matched)),
        "missing": sorted(list(missing))
    }


def extract_experience(exp_text):
    """Extract numeric experience safely."""
    matches = re.findall(r"\d+", str(exp_text))
    return int(matches[0]) if matches else 0


def search_jobs(user_skills: str, user_experience: int, top_n: int = 5) -> list:
    # Improved query representation
    query_text = f"{user_skills} with {user_experience} years experience"
    query_embedding = model.encode([query_text]).astype("float32")
    faiss.normalize_L2(query_embedding)

    # Search FAISS
    scores, indices = index.search(query_embedding, top_n * 3)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        job = jobs[idx]

        # Experience filtering
        job_exp = extract_experience(job["YearsOfExperience"])
        if abs(job_exp - user_experience) > 2:
            continue

        # Skill gap analysis
        gap = skill_gap(user_skills, job["Skills"])

        # Skill match ratio
        job_skill_set = clean_skills(job["Skills"])
        skill_match_ratio = len(gap["matched"]) / max(len(job_skill_set), 1)

        # Final ranking score (hybrid)
        final_score = (0.7 * float(score)) + (0.3 * skill_match_ratio)

        results.append({
            "title": job["Title"],
            "skills": job["Skills"],
            "experience_level": job["ExperienceLevel"],
            "years_required": job["YearsOfExperience"],
            "similarity_score": round(float(score), 3),
            "final_score": round(final_score, 3),
            "matched_skills": gap["matched"],
            "missing_skills": gap["missing"]
        })

        if len(results) >= top_n:
            break

    # Fallback handling
    if not results:
        return [{
            "message": "No strong matches found. Try adjusting skills or experience."
        }]

    return results
