
import requests
from multi_agent.vector_store import search_knowledge

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"


def run_rag_agent(student, risk_result):

    # Step 1: Prepare student academic information
    query = f"""
    Student academic risk profile:

    Attendance: {student.get('attendance')}%
    Internal marks: {student.get('internal_marks')}
    CGPA: {student.get('cgpa')}
    Backlogs: {student.get('backlogs')}
    Assignment completion: {student.get('assignment_rate')}%
    Lab performance: {student.get('lab_performance')}
    LMS activity: {student.get('lms_activity')}%

    Machine learning risk level: {risk_result['risk_level']}
    Predicted dropout probability: {risk_result['dropout_probability']}%

    Find relevant academic support guidelines.
    """

    # Step 2: Retrieve relevant knowledge from ChromaDB
    retrieved_docs = search_knowledge(query, top_k=4)

    context = "\n\n".join(
        f"Source: {doc['source']}\n{doc['text']}"
        for doc in retrieved_docs
    )

    # Step 3: Generate the academic support analysis
    prompt = f"""
    You are the StudentGuard AI academic support agent.

    IMPORTANT RULE:
    Agent 1 is the authoritative source for the student's
    predicted risk category.

    STUDENT RISK FROM AGENT 1:
    {risk_result['risk_level']}

    MODEL-ESTIMATED DROPOUT PROBABILITY:
    {risk_result['dropout_probability']}%

    You MUST use the exact risk category provided by Agent 1.
    Do not independently change or assign another risk category.

    RETRIEVED KNOWLEDGE:
    {context}

    STUDENT ACADEMIC INFORMATION:
    {query}

    YOUR TASK:

    1. ACADEMIC RISK EXPLANATION
    - Explain the student's academic condition.
    - State the exact risk category from Agent 1.
    - Identify academic strengths and weaknesses.
    - Do not contradict Agent 1's prediction.
    - Do not describe the prediction as a confirmed outcome.

    2. PERSONALIZED SUPPORT INTERVENTIONS

    Generate exactly THREE practical interventions.

    For each intervention include:
    - Intervention title
    - Reason for recommending it
    - Specific action to be taken
    - Expected improvement

    Use retrieved knowledge wherever relevant.

    3. MONITORING RECOMMENDATIONS
    - Suggest measurable indicators to monitor.
    - Recommend suitable faculty follow-up.
    - Keep recommendations realistic and specific.

    IMPORTANT RESTRICTIONS:
    - Do not invent college rules or institutional policies.
    - Do not invent student information or academic scores.
    - Treat retrieved knowledge as general demonstration guidance.
    - Present suggested targets as recommendations,
      not official institutional requirements.
    - Keep the explanation clear, professional, and concise.

    Use clear headings and bullet points.
    """

    # Step 4: Generate response using local Ollama model
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    # Step 5: Return answer and retrieved sources
    return {
        "answer": response.json()["response"],
        "sources": list({
            doc["source"] for doc in retrieved_docs
        }),
        "retrieved_docs": retrieved_docs
    }
