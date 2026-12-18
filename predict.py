
import joblib
import pandas as pd


def load_trained_model():

    saved_data = joblib.load("models/dropout_model.pkl")

    model = saved_data["model"]
    feature_columns = saved_data["feature_columns"]

    return model, feature_columns


def predict_dropout(student_data):

    # Load our trained model
    model, feature_columns = load_trained_model()

    # Convert student information into a DataFrame
    student_df = pd.DataFrame([student_data])

    # Convert branch into numerical columns
    student_df = pd.get_dummies(
        student_df,
        columns=["branch"],
        dtype=int
    )

    # Match the exact columns used during training
    student_df = student_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict dropout probability
    probability = model.predict_proba(student_df)[0][1]

    # Classify risk
    if probability >= 0.60:
        risk = "High Risk"

    elif probability >= 0.30:
        risk = "Medium Risk"

    else:
        risk = "Low Risk"

    return {
        "dropout_probability": round(probability * 100, 2),
        "risk_level": risk
    }
