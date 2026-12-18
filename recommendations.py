
def generate_recommendations(student):

    recommendations = []

    # Attendance support
    if student["attendance"] < 75:
        recommendations.append(
            "Schedule a faculty meeting to discuss attendance difficulties."
        )

    # Internal marks support
    if student["internal_marks"] < 50:
        recommendations.append(
            "Provide additional subject-wise academic coaching."
        )

    # Backlog support
    if student["backlogs"] >= 2:
        recommendations.append(
            "Enroll the student in backlog-clearing remedial sessions."
        )

    # CGPA support
    if student["cgpa"] < 6.0:
        recommendations.append(
            "Create an individual academic improvement plan."
        )

    # Assignment support
    if student["assignment_rate"] < 60:
        recommendations.append(
            "Provide assignment guidance and regular progress monitoring."
        )

    # Lab support
    if student["lab_performance"] < 50:
        recommendations.append(
            "Arrange additional practical laboratory assistance."
        )

    # LMS engagement support
    if student["lms_activity"] < 40:
        recommendations.append(
            "Encourage participation in online learning resources."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular academic monitoring and mentoring."
        )

    return recommendations
