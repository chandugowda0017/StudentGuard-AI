
from database import (
    initialize_database,
    save_intervention,
    get_interventions
)

# Create database
initialize_database()

print("Database initialized successfully!")

# Save a sample intervention
save_intervention(
    "S0005",
    "Faculty Mentor",
    "Provided attendance guidance and academic support.",
    "2026-12-16"
)

print("Intervention saved successfully!")

# Retrieve records
records = get_interventions("S0005")

print("\nSTUDENT INTERVENTION HISTORY")

for record in records:
    print(record)
