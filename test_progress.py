
from database import (
    initialize_database,
    save_progress_review,
    get_progress_reviews
)

initialize_database()

save_progress_review(
    student_id="S0005",
    attendance=78,
    cgpa=6.4,
    backlogs=1,
    internal_marks=65,
    faculty_notes="Improved attendance and subject performance.",
    review_date="2026-12-15"
)

print("Progress review saved successfully!")

records = get_progress_reviews("S0005")

print("\nSTUDENT PROGRESS HISTORY")

for record in records:
    print(record)
