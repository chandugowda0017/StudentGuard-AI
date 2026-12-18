
from predict import predict_dropout

# Sample engineering student
student = {
    "branch": "CSE",
    "attendance": 55,
    "internal_marks": 38,
    "cgpa": 5.2,
    "backlogs": 3,
    "assignment_rate": 50,
    "lab_performance": 45,
    "previous_sgpa": 6.0,
    "lms_activity": 40
}

# Call prediction function
result = predict_dropout(student)

print("\nSTUDENT DROPOUT RISK ANALYSIS")
print("--------------------------------")

print("Student ID: S0001")

print(
    "Dropout Probability:",
    result["dropout_probability"], "%"
)

print("Risk Level:", result["risk_level"])
