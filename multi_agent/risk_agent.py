
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import predict_dropout


def run_risk_agent(student):

    prediction = predict_dropout(student)

    return {
        "student": student,
        "risk_level": prediction["risk_level"],
        "dropout_probability": prediction["dropout_probability"],
        "analysis": prediction
    }
