from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from matcher import search_jobs
from llm_explainer import explain_match

app = FastAPI(title="Smart Job Match API", version="1.0")


class JobRequest(BaseModel):
    skills: str
    experience_years: int
    top_n: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/match")
def match_jobs(request: JobRequest):
    if not request.skills.strip():
        raise HTTPException(status_code=400, detail="Skills cannot be empty")

    results = search_jobs(request.skills, request.experience_years, request.top_n)

    if not results:
        return {"message": "No matching jobs found", "results": []}

    # Add LLM explanation for top 3 only
    for job in results[:3]:
        try:
            job["explanation"] = explain_match(
                request.skills,
                request.experience_years,
                job
            )
        except Exception:
            job["explanation"] = "Explanation unavailable"

    return {
        "total_matches": len(results),
        "explained_results": min(3, len(results)),
        "results": results
    }