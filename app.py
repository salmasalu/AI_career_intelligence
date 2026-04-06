import streamlit as st
import httpx

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AI Career Intelligence",
    page_icon="🎯",
    layout="wide"
)

# Header
st.title("🎯 AI Career Intelligence & Job Matcher")
st.caption("Semantic matching using Sentence-BERT + FAISS + LLM-powered insights")

st.divider()

# Input Section
col1, col2 = st.columns([3, 1])

with col1:
    user_skills = st.text_area(
        "Your Skills",
        placeholder="e.g. Python, Machine Learning, FastAPI, SQL, Docker",
        height=120
    )

with col2:
    experience = st.number_input(
        "Years of Experience",
        min_value=0,
        max_value=20,
        value=0
    )

    top_n = st.slider(
        "Number of Results",
        min_value=3,
        max_value=10,
        value=5
    )

st.divider()

search = st.button("🔍 Find Matching Jobs", use_container_width=True)

# Search Logic
if search:
    if not user_skills.strip():
        st.warning("⚠️ Please enter your skills.")
    else:
        with st.spinner("🔍 Matching jobs and analyzing skill gaps..."):
            try:
                response = httpx.post(
                    f"{API_URL}/match",
                    json={
                        "skills": user_skills,
                        "experience_years": experience,
                        "top_n": top_n
                    },
                    timeout=60
                )

                if response.status_code != 200:
                    st.error("❌ API error. Please try again.")
                    st.stop()

                data = response.json()

                if not data.get("results"):
                    st.info("No matching jobs found. Try broader skills.")
                    st.stop()

                st.success(f"✅ Found {data['total_matches']} matching jobs")
                st.caption(f"Showing AI insights for top {data.get('explained_results', 0)} results")

                st.divider()

                # Display Results
                for i, job in enumerate(data["results"]):

                    badge = (
                        "🥇" if i == 0 else
                        "🥈" if i == 1 else
                        "🥉" if i == 2 else
                        "📌"
                    )

                    with st.expander(
                        f"{badge} {job['title']} | Score: {job.get('final_score', 0)} | {job['experience_level']}",
                        expanded=(i < 2)
                    ):
                        col_a, col_b = st.columns(2)

                        # Matched Skills
                        with col_a:
                            st.markdown("### ✅ Matched Skills")
                            if job["matched_skills"]:
                                st.write(", ".join(job["matched_skills"]))
                            else:
                                st.caption("No direct matches")

                        # Missing Skills
                        with col_b:
                            st.markdown("### ❗ Missing Skills")
                            if job["missing_skills"]:
                                st.write(", ".join(job["missing_skills"][:8]))
                            else:
                                st.caption("You have all required skills!")

                        # Scores
                        st.markdown("### 📊 Scores")
                        st.write(f"Similarity Score: {job.get('similarity_score', 'N/A')}")
                        st.write(f"Final Match Score: {job.get('final_score', 'N/A')}")

                        # LLM Explanation
                        if "explanation" in job:
                            st.divider()
                            st.markdown("### 🤖 AI Career Insight")
                            st.success(job["explanation"])

            except Exception as e:
                st.error(f"❌ Could not connect to API: {str(e)}")
                st.caption("Make sure FastAPI is running: uvicorn api:app --reload")