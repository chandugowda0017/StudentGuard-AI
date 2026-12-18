
from coordinator import run_multi_agent_system

student = {
    "student_id": "DEMO_TEST",
    "branch": "CSE",
    "semester": 5,
    "attendance": 48,
    "internal_marks": 42,
    "cgpa": 5.1,
    "backlogs": 3,
    "assignment_rate": 35,
    "lab_performance": 45,
    "previous_sgpa": 5.4,
    "lms_activity": 30
}

result = run_multi_agent_system(student)

print("\n========== AGENT 1: RISK ANALYSIS ==========")
print("Risk:", result["risk_analysis"]["risk_level"])
print("Probability:", result["risk_analysis"]["dropout_probability"], "%")

print("\n========== AGENT 2: RAG SUPPORT PLAN ==========")
print(result["support_plan"])

print("\n========== RETRIEVED KNOWLEDGE SOURCES ==========")
for source in result["sources"]:
    print("-", source)
