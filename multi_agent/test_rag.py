
from rag_agent import run_rag_agent

student = {
    "attendance": 48,
    "internal_marks": 42,
    "cgpa": 5.1,
    "backlogs": 3,
    "assignment_rate": 35,
    "lab_performance": 45,
    "lms_activity": 30
}

result = run_rag_agent(student)

print("\n===== RAG AGENT RESPONSE =====\n")
print(result["answer"])

print("\n===== RETRIEVED SOURCES =====")
for source in result["sources"]:
    print("-", source)

