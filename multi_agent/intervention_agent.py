
import os
import requests
import streamlit as st

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"


def get_groq_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def run_intervention_agent(student, risk_result, rag_result):

    api_key = get_groq_api_key()

    if not api_key:
        raise ValueError("Groq API key is not configured.")

    prompt = f"""
    You are Agent 3: StudentGuard AI Intelligent
    Intervention Planner.

    STUDENT ACADEMIC INFORMATION:
    {student}

    AGENT 1 RISK ANALYSIS:
    Risk level: {risk_result['risk_level']}
    Model-estimated dropout probability:
    {risk_result['dropout_probability']}%

    AGENT 2 RAG SUPPORT ANALYSIS:
    {rag_result['answer']}

    YOUR TASK:

    Create a structured and personalized student
    intervention plan.

    Include:

    1. Priority academic concern.
    2. Three specific intervention actions.
    3. Faculty responsibility for each action.
    4. Suggested follow-up schedule.
    5. Measurable success indicators.

    RULES:
    - Follow Agent 1's exact risk category.
    - Use Agent 2's retrieved recommendations.
    - Do not invent academic information.
    - Do not invent institutional policies.
    - Present targets as suggestions, not official rules.
    - Require faculty approval before implementation.
    - Keep the plan clear and practical.

    Use headings and bullet points.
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

    return response.json()["choices"][0]["message"]["content"]
