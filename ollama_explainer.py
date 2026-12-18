
import requests
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def generate_student_explanation(student):

    prompt = f"""
    You are an academic student-support assistant
    for an engineering college.

    Analyze the following academic information:

    Attendance: {student['attendance']}%
    Internal Marks: {student['internal_marks']}
    CGPA: {student['cgpa']}
    Backlogs: {student['backlogs']}
    Assignment Completion: {student['assignment_rate']}%
    Lab Performance: {student['lab_performance']}%
    Previous SGPA: {student['previous_sgpa']}
    LMS Activity: {student['lms_activity']}%

    Provide:

    1. Academic warning signs.
    2. Possible academic difficulties.
    3. Three personalized support recommendations.
    4. Suggested faculty mentor discussion points.
    5. A follow-up plan.

    Be supportive and non-judgmental.

    Do not assume personal circumstances.
    Do not claim that dropout is certain.
    Explain that faculty must verify the information.
    """

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result["response"]

    except requests.exceptions.ConnectionError:

        return "Error: Ollama is not running. Please start Ollama."

    except requests.exceptions.Timeout:

        return "Error: AI response timed out. Please try again."

    except requests.exceptions.RequestException as error:

        return f"Ollama request failed: {error}"
