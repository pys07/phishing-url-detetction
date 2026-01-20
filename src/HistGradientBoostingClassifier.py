# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import HistGradientBoostingClassifier
# from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# # Load dataset
# file_path = "Z:\\phishing-url-detetction\\data\\processed\\test_data_deduped.csv"
# df = pd.read_csv(file_path)

# features = [
#     "url_length",
#     "dot_count",
#     "hyphen_count",
#     "numeric_count",
#     "special_char_count",
#     "is_unusual_tld",
#     "nsfw_flag"
# ]

# X = df[features]
# y = df["label"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y,
#     test_size=0.2,
#     stratify=y,
#     random_state=42
# )

# # Train HGB
# model = HistGradientBoostingClassifier(
#     max_depth=8,
#     learning_rate=0.1,
#     max_iter=200,
#     random_state=42
# )

# model.fit(X_train, y_train)

# # Evaluate
# threshold = 0.65
# y_prob = model.predict_proba(X_test)[:, 1]
# y_pred = (y_prob >= threshold).astype(int)

# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))
# print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

# # print("Total rows:", len(df))
# # print("Unique URLs:", df['url'].nunique())

# # print("Before dedup:", len(df))
# # df = df.drop_duplicates(subset="url")
# # print("After dedup:", len(df))

# # df.to_csv(
# #     "Z:\\phishing-url-detetction\\data\\processed\\test_data_deduped.csv",
# #     index=False
# # )


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

# ----------------------------
# Load dataset
# ----------------------------
file_path = "Z:\\phishing-url-detetction\\data\\processed\\test_data_deduped.csv"
df = pd.read_csv(file_path)

features = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "numeric_count",
    "special_char_count",
    "is_unusual_tld",
    "nsfw_flag"
]

X = df[features]
y = df["label"]

# ----------------------------
# Train / Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ----------------------------
# Class weighting (phishing more costly)
# ----------------------------
sample_weights = compute_sample_weight(
    class_weight={0: 1, 1: 2},
    y=y_train
)

# ----------------------------
# Model
# ----------------------------
model = HistGradientBoostingClassifier(
    max_depth=6,          # reduced for generalization
    learning_rate=0.1,
    max_iter=200,
    random_state=42
)

model.fit(X_train, y_train, sample_weight=sample_weights)

# ----------------------------
# Evaluation with threshold control
# ----------------------------
y_prob = model.predict_proba(X_test)[:, 1]

THRESHOLD = 0.65  # tune between 0.6 – 0.7
y_pred = (y_prob >= THRESHOLD).astype(int)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

