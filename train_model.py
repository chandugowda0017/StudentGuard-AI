
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from preprocess import preprocess_dataset


def train_model():

    # Step 1: Get preprocessed student data
    X, y = preprocess_dataset()

    # Step 2: Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Step 3: Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    # Step 4: Train the model
    model.fit(X_train, y_train)

    print("\nModel training completed!")

    # Step 5: Predict test data
    y_pred = model.predict(X_test)

    # Step 6: Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)

    print("\nMODEL EVALUATION")
    print("-------------------------")

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    if len(set(y_test)) == 2:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
        print("\nROC-AUC:", round(auc, 3))

    # Step 7: Save the trained model
    os.makedirs("models", exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns)
        },
        "models/dropout_model.pkl"
    )

    print("\nModel saved successfully!")
    print("Location: models/dropout_model.pkl")

    return model


if __name__ == "__main__":
    train_model()
