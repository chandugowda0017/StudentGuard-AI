
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"


def run_intervention_agent(student, risk_result, rag_result):

    evidence = "\n\n".join(
        f"Source: {doc['source']}\n{doc['text']}"
        for doc in rag_result["retrieved_docs"]
    )

    prompt = f"""
You are Agent 3, the Student Support Planning Agent.

STUDENT:
{student.get('student_id', 'Unknown')}

RISK LEVEL:
{risk_result['risk_level']}

MODEL SCORE:
{risk_result['dropout_probability']}%

RAG RECOMMENDATIONS:
{rag_result['answer']}

RETRIEVED EVIDENCE:
{evidence}

Create a practical faculty support plan.

Return these sections:

1. PRIORITY:
Identify the most important academic concern.

2. ACTION PLAN:
Give three specific support actions.

3. FACULTY RESPONSIBILITY:
Explain what the faculty mentor should do.

4. FOLLOW-UP:
Suggest a reasonable review timeline.

5. SUCCESS INDICATORS:
Mention measurable indicators such as attendance,
internal marks, CGPA or assignment completion.

RULES:
- Use the supplied student information and evidence.
- Do not invent college policies.
- Do not guarantee dropout prevention.
- Faculty must approve every intervention.
- Do not invent student circumstances.
"""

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

    return response.json()["response"]
