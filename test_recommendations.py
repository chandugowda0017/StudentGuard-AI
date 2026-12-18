
from recommendations import generate_recommendations

student = {
    "attendance": 55,
    "internal_marks": 38,
    "cgpa": 5.2,
    "backlogs": 3,
    "assignment_rate": 50,
    "lab_performance": 45,
    "lms_activity": 30
}

recommendations = generate_recommendations(student)

print("\nPERSONALIZED STUDENT SUPPORT")
print("--------------------------------")

for recommendation in recommendations:
    print("-", recommendation)
