from groq import Groq
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def explain_match(user_skills: str, user_experience: int, job: dict) -> str:
    prompt = f"""
You are an AI career assistant.

Candidate Skills: {user_skills}
Experience: {user_experience} years

Job Title: {job['title']}
Required Skills: {job['skills']}

Matched Skills: {', '.join(job['matched_skills']) if job['matched_skills'] else 'None'}
Missing Skills: {', '.join(job['missing_skills'][:5]) if job['missing_skills'] else 'None'}

STRICT RULES:
- Output EXACTLY 3 lines
- Each line must be ONE short sentence (max 15 words)
- No generic phrases like "this job fits because"
- MUST reference matched OR missing skills explicitly
- Be specific and direct

Line 1: Fit analysis using matched/missing skills  
Line 2: 2 missing skills to improve  
Line 3: One concrete action to improve profile
"""
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=150
        )

        text = response.choices[0].message.content.strip()

        # Split properly even if model doesn't use newlines
        import re
        lines = re.split(r"Line \d:|\n", text)

        # Clean empty + strip
        lines = [line.strip() for line in lines if line.strip()]

        # Take only first 3 meaningful lines
        clean_output = "\n".join(lines[:3])

        return clean_output
    except Exception as e:
        return f"Explanation unavailable: {str(e)}"


#  Test block
if __name__ == "__main__":
    sample_job = {
        "title": "Machine Learning Engineer",
        "skills": "Python, Machine Learning, Deep Learning, TensorFlow",
        "years_required": "2-4",
        "matched_skills": ["python", "machine learning"],
        "missing_skills": ["deep learning", "tensorflow"],
        "final_score": 0.78
    }

    result = explain_match(
        user_skills="python, machine learning",
        user_experience=2,
        job=sample_job
    )

    print(result)