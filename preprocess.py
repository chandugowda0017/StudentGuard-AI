
import pandas as pd

# Columns required for our ML model
FEATURE_COLUMNS = [
    "branch",
    "attendance",
    "internal_marks",
    "cgpa",
    "backlogs",
    "assignment_rate",
    "lab_performance",
    "previous_sgpa",
    "lms_activity"
]

TARGET_COLUMN = "dropout"


def load_dataset(file_path="data/student_data.csv"):

    # Read CSV file
    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Total records:", len(df))

    return df


def clean_data(df):

    # Remove duplicate records
    df = df.drop_duplicates(subset=["student_id"])

    # Handle missing numerical values
    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:
        df[column] = df[column].fillna(
            df[column].median()
        )

    # Handle missing categorical values
    df["branch"] = df["branch"].fillna(
        df["branch"].mode()[0]
    )

    return df


def prepare_data(df):

    # Check whether required columns exist
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select input features
    X = df[FEATURE_COLUMNS].copy()

    # Select target variable
    y = df[TARGET_COLUMN].astype(int)

    # Convert branch names into numerical columns
    X = pd.get_dummies(
        X,
        columns=["branch"],
        dtype=int
    )

    return X, y


def preprocess_dataset(file_path="data/student_data.csv"):

    df = load_dataset(file_path)

    df = clean_data(df)

    X, y = prepare_data(df)

    print("\nPreprocessing completed!")
    print("Input features:", X.shape)
    print("Target values:", y.shape)

    return X, y
