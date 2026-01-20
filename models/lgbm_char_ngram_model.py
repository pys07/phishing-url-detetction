import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from scipy.sparse import hstack, csr_matrix
import lightgbm as lgb

# ----------------------------
# Load dataset
# ----------------------------
file_path = "Z:\\phishing-url-detetction\\data\\processed\\test_data_labeled.csv"
df = pd.read_csv(file_path)

# ----------------------------
# Structured features
# ----------------------------
structured_features = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "numeric_count",
    "special_char_count",
    "is_unusual_tld",
    "nsfw_flag"
]

X_structured = df[structured_features]
y = df["label"]

# ----------------------------
# Character n-grams from URL
# ----------------------------
X_text = df["url"].str.lower()

# ----------------------------
# Train/Test split
# ----------------------------
X_struct_train, X_struct_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_structured,
    X_text,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ----------------------------
# TF-IDF vectorizer
# ----------------------------
tfidf = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3,5),
    max_features=50000
)
X_text_train_tfidf = tfidf.fit_transform(X_text_train)
X_text_test_tfidf = tfidf.transform(X_text_test)

# ----------------------------
# Standardize structured features
# ----------------------------
scaler = StandardScaler()
X_struct_train_scaled = scaler.fit_transform(X_struct_train)
X_struct_test_scaled = scaler.transform(X_struct_test)

# ----------------------------
# Combine structured + n-grams (sparse)
# ----------------------------
X_train_combined = hstack([csr_matrix(X_struct_train_scaled), X_text_train_tfidf])
X_test_combined = hstack([csr_matrix(X_struct_test_scaled), X_text_test_tfidf])

# ----------------------------
# Class weighting
# ----------------------------
sample_weights = compute_sample_weight({0:1.2, 1:1}, y_train)

df["path_length"] = df["url"].apply(lambda x: len(str(x).split('/', 3)[-1]))
structured_features.append("path_length")

# ----------------------------
# Train LGBMClassifier
# ----------------------------
model = lgb.LGBMClassifier(
    boosting_type='gbdt',
    objective='binary',
    learning_rate=0.05,
    max_depth=5,
    n_estimators=300,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42
)


# Corrected fit call without early_stopping_rounds
model.fit(
    X_train_combined,
    y_train,
    sample_weight=sample_weights,
    eval_set=[(X_test_combined, y_test)],
    eval_metric='auc'
)

import joblib

# Save the trained model
joblib.dump(model, "Z:\\phishing-url-detetction\\models\\lgbm_char_ngram_model.pkl")

# Save the TF-IDF vectorizer and scaler
joblib.dump(tfidf, "Z:\\phishing-url-detetction\\models\\tfidf_vectorizer.pkl")
joblib.dump(scaler, "Z:\\phishing-url-detetction\\models\\scaler.pkl")

print("Model, TF-IDF vectorizer, and scaler saved successfully!")


# ----------------------------
# Predict & Evaluate
# ----------------------------
y_prob = model.predict_proba(X_test_combined)[:, 1]
t = 0.7  # threshold
y_pred = (y_prob >= t).astype(int)



print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

