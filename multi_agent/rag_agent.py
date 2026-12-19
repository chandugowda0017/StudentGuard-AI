
import os
import requests
import streamlit as st

from multi_agent.vector_store import search_knowledge

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"


def get_groq_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def run_rag_agent(student, risk_result):

    api_key = get_groq_api_key()

    if not api_key:
        raise ValueError("Groq API key is not configured.")

    query = f"""
    Student academic profile:

    Attendance: {student.get('attendance')}%
    Internal marks: {student.get('internal_marks')}
    CGPA: {student.get('cgpa')}
    Backlogs: {student.get('backlogs')}
    Assignment completion: {student.get('assignment_rate')}%
    Lab performance: {student.get('lab_performance')}
    LMS activity: {student.get('lms_activity')}%

    Agent 1 risk level: {risk_result['risk_level']}
    Model-estimated dropout probability:
    {risk_result['dropout_probability']}%
    """

    retrieved_docs = search_knowledge(query, top_k=4)

    context = "\n\n".join(
        f"Source: {doc['source']}\n{doc['text']}"
        for doc in retrieved_docs
    )

    prompt = f"""
    You are the StudentGuard AI academic support agent.

    Agent 1 is the authoritative source of the risk category.

    Risk category: {risk_result['risk_level']}
    Model-estimated probability:
    {risk_result['dropout_probability']}%

    You MUST retain the exact risk category from Agent 1.

    Student academic information:
    {query}

    Retrieved knowledge:
    {context}

    Tasks:

    1. Explain the student's academic condition.
    2. Identify strengths and weaknesses.
    3. Generate exactly THREE personalized academic
       support interventions.
    4. Explain the reason and expected improvement
       for each intervention.
    5. Suggest measurable progress indicators
       and faculty follow-up.

    Restrictions:
    - Do not invent student information.
    - Do not invent college policies.
    - Treat retrieved knowledge as demonstration guidance.
    - Do not describe model predictions as confirmed outcomes.
    - Keep recommendations concise and practical.

    Use clear headings and bullet points.
    """

    response = requests.post(
        GROQ_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.3,
            "max_tokens": 1800
        },
        timeout=120
    )

    response.raise_for_status()

    answer = response.json()["choices"][0]["message"]["content"]

    return {
        "answer": answer,
        "sources": list({
            doc["source"] for doc in retrieved_docs
        }),
        "retrieved_docs": retrieved_docs
    }
