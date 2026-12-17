
import re
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Project directory
BASE_DIR = Path(__file__).parent

DATASET_PATH = BASE_DIR / "data.csv"
CLEAN_DATASET_PATH = BASE_DIR / "data_fixed.csv"

MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


# -----------------------------------------
# 1. LOAD AND CLEAN DATASET
# -----------------------------------------

def load_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:
        lines = file.read().splitlines()

    records = []
    buffer = []

    for line in lines[1:]:

        if line.strip() == '"':
            continue

        buffer.append(line)

        match = re.search(r",(spam|normal)\"?\s*$", line)

        if match:
            label = match.group(1)

            # Remove the label from the last line
            buffer[-1] = re.sub(
                r",(spam|normal)\"?\s*$",
                "",
                buffer[-1]
            )

            email_parts = []

            for fragment in buffer:
                text = fragment.strip().strip('"')
                text = text.replace('""', '"')
                email_parts.append(text)

            email = " ".join(email_parts).strip()

            records.append([email, label])
            buffer = []

    dataset = pd.DataFrame(
        records,
        columns=["input", "output"]
    )

    if dataset.empty:
        raise ValueError("No valid records found in the dataset.")

    dataset.to_csv(CLEAN_DATASET_PATH, index=False)

    print("Dataset loaded and cleaned successfully!")
    print("\nFirst five records:")
    print(dataset.head())

    print("\nDataset shape:", dataset.shape)
    print("\nClass distribution:")
    print(dataset["output"].value_counts())

    return dataset


# -----------------------------------------
# 2. PREPARE TRAINING AND TESTING DATA
# -----------------------------------------

def prepare_data(dataset):

    X = dataset["input"]
    y = dataset["output"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# -----------------------------------------
# 3. CONVERT TEXT INTO NUMERICAL FEATURES
# -----------------------------------------

def vectorize_data(X_train, X_test):

    vectorizer = TfidfVectorizer()

    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    print("\nText vectorization completed!")

    return vectorizer, X_train_vectorized, X_test_vectorized


# -----------------------------------------
# 4. TRAIN THE MACHINE LEARNING MODEL
# -----------------------------------------

def train_model(X_train_vectorized, y_train):

    model = MultinomialNB()

    model.fit(X_train_vectorized, y_train)

    print("\nModel training completed!")

    return model


# -----------------------------------------
# 5. EVALUATE THE MODEL
# -----------------------------------------

def evaluate_model(model, X_test_vectorized, y_test):

    y_pred = model.predict(X_test_vectorized)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# -----------------------------------------
# 6. TEST WITH CUSTOM EMAIL MESSAGES
# -----------------------------------------

def test_email(model, vectorizer):

    test_emails = [
        "Congratulations! You won a free gift. Click here to claim your prize.",
        "Hello, please attend the meeting tomorrow at 10 AM."
    ]

    email_vectors = vectorizer.transform(test_emails)

    predictions = model.predict(email_vectors)

    print("\nCustom Email Predictions:")

    for email, prediction in zip(test_emails, predictions):

        print("\nEmail:", email)
        print("Prediction:", prediction)


# -----------------------------------------
# 7. SAVE TRAINED MODEL AND VECTORIZER
# -----------------------------------------

def save_model(model, vectorizer):

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("\nModel saved successfully!")
    print("Vectorizer saved successfully!")


# -----------------------------------------
# 8. MAIN FUNCTION
# -----------------------------------------

def main():

    dataset = load_dataset()

    X_train, X_test, y_train, y_test = prepare_data(dataset)

    vectorizer, X_train_vectorized, X_test_vectorized = vectorize_data(
        X_train,
        X_test
    )

    model = train_model(X_train_vectorized, y_train)

    evaluate_model(model, X_test_vectorized, y_test)

    test_email(model, vectorizer)

    save_model(model, vectorizer)


if __name__ == "__main__":
    main()
