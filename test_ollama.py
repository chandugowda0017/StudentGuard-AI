
from ollama_explainer import generate_student_explanation


student = {
    "attendance": 55,
    "internal_marks": 38,
    "cgpa": 5.2,
    "backlogs": 3,
    "assignment_rate": 50,
    "lab_performance": 45,
    "previous_sgpa": 6.0,
    "lms_activity": 30
}


print("\nSTUDENTGUARD AI")
print("==========================")

print("Generating AI explanation...\n")

explanation = generate_student_explanation(student)

print(explanation)
