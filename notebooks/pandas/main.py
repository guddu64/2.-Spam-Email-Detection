
import pandas as pd
import re
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------
# 1. LOAD AND REPAIR CSV DATASET
# ---------------------------------

file_path = Path(__file__).parent / "data.csv"

with open(file_path, "r", encoding="utf-8", errors="replace") as file:
    lines = file.read().splitlines()

records = []
buffer = []

for line in lines[1:]:  # Skip incorrect header

    if line.strip() == '"':
        continue

    buffer.append(line)

    match = re.search(r",(spam|normal)\"?\s*$", line)

    if match:
        label = match.group(1)

        parts = []

        for fragment in buffer:
            text = fragment.strip().strip('"')
            text = text.replace('""', '"')
            parts.append(text)

        email = " ".join(parts)

        email = email[:-(len(label) + 1)]
        email = email.rstrip('"').strip()

        records.append([email, label])
        buffer = []

# Create a clean DataFrame
dataset = pd.DataFrame(records, columns=["input", "output"])

# Save repaired dataset
fixed_path = Path(__file__).parent / "data_fixed.csv"
dataset.to_csv(fixed_path, index=False)

print("Dataset repaired successfully!")
print(dataset.head())
print(dataset.shape)
print(dataset["output"].value_counts())


# ---------------------------------
# 2. DEFINE INPUT AND OUTPUT
# ---------------------------------

x = dataset["input"]
y = dataset["output"]


# ---------------------------------
# 3. SPLIT DATASET
# ---------------------------------

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", len(x_train))
print("Testing data:", len(x_test))


# ---------------------------------
# 4. TEXT VECTORIZATION
# ---------------------------------

vectorizer = TfidfVectorizer()

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

print("Text converted into numerical features!")


# ---------------------------------
# 5. TRAIN MACHINE LEARNING MODEL
# ---------------------------------

model = MultinomialNB()

model.fit(x_train_vectorized, y_train)

print("Model training completed!")


# ---------------------------------
# 6. MODEL PREDICTION
# ---------------------------------

y_pred = model.predict(x_test_vectorized)


# ---------------------------------
# 7. MODEL EVALUATION
# ---------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------------------------------
# 8. TEST YOUR OWN EMAIL
# ---------------------------------

email = [
    "Congratulations! You won a free gift. Click here to claim your prize."
]

email_vectorized = vectorizer.transform(email)

prediction = model.predict(email_vectorized)

print("\nEmail:", email[0])
print("Prediction:", prediction[0])


# ---------------------------------
# 9. ANOTHER TEST
# ---------------------------------

email2 = [
    "Hello, please attend the meeting tomorrow at 10 AM."
]

email2_vectorized = vectorizer.transform(email2)

prediction2 = model.predict(email2_vectorized)

print("\nEmail:", email2[0])
print("Prediction:", prediction2[0])
