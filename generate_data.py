
import pandas as pd
import numpy as np
import os

# Make results reproducible
np.random.seed(42)

# Number of sample engineering students
NUM_STUDENTS = 600

branches = ["CSE", "AIML", "ISE", "ECE", "ME", "CIVIL"]

data = []

for i in range(NUM_STUDENTS):

    attendance = np.random.randint(40, 101)
    internal_marks = np.random.randint(20, 101)
    cgpa = round(np.random.uniform(4.0, 10.0), 2)
    backlogs = np.random.randint(0, 6)
    assignment_rate = np.random.randint(30, 101)
    lab_performance = np.random.randint(25, 101)
    previous_sgpa = round(np.random.uniform(4.0, 10.0), 2)
    lms_activity = np.random.randint(20, 101)

    # Simulated probability for demonstration only
    risk_signal = (
        (75 - attendance) * 0.025
        + (50 - internal_marks) * 0.015
        + backlogs * 0.12
        + (70 - assignment_rate) * 0.008
        + (70 - lab_performance) * 0.006
        + (6.5 - cgpa) * 0.08
        + (6.5 - previous_sgpa) * 0.06
    )

    probability = 1 / (1 + np.exp(-risk_signal))

    dropout = np.random.binomial(1, probability)

    data.append({
        "student_id": f"S{i+1:04d}",
        "branch": np.random.choice(branches),
        "semester": np.random.randint(1, 9),
        "attendance": attendance,
        "internal_marks": internal_marks,
        "cgpa": cgpa,
        "backlogs": backlogs,
        "assignment_rate": assignment_rate,
        "lab_performance": lab_performance,
        "previous_sgpa": previous_sgpa,
        "lms_activity": lms_activity,
        "dropout": dropout
    })

# Convert records into a DataFrame
df = pd.DataFrame(data)

# Create data folder if it does not exist
os.makedirs("data", exist_ok=True)

# Save dataset as CSV
df.to_csv("data/student_data.csv", index=False)

print("Sample dataset created successfully!")
print("Total students:", len(df))
print("\nFirst five records:")
print(df.head())

print("\nOutcome distribution:")
print(df["dropout"].value_counts())

