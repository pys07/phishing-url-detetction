import pandas as pd
import joblib
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import StandardScaler

from scipy.sparse import hstack, csr_matrix

# ----------------------------
# Load dataset
# ----------------------------
file_path = "Z:\\phishing-url-detection\\data\\processed\\test_data_deduped.csv"
df = pd.read_csv(file_path)

# OPTIONAL: use during experimentation to save RAM
df = df.sample(frac=0.4, random_state=42)

# ----------------------------
# Feature engineering
# ----------------------------
df["url"] = df["url"].astype(str).str.lower()
df["path_length"] = df["url"].apply(lambda x: len(x.split('/', 3)[-1]))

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
X_text = df["url"]
y = df["label"]

# ----------------------------
# Train / Test split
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
# 🔥 SCALE STRUCTURED FEATURES
# ----------------------------
scaler = StandardScaler()

X_struct_train_scaled = scaler.fit_transform(X_struct_train)
X_struct_test_scaled = scaler.transform(X_struct_test)

# ----------------------------
# TF-IDF (CHAR N-GRAMS)
# ----------------------------
tfidf = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    max_features=20000,
    min_df=3
)

X_text_train_tfidf = tfidf.fit_transform(X_text_train)
X_text_test_tfidf = tfidf.transform(X_text_test)

# ----------------------------
# Structured features → sparse
# ----------------------------
X_struct_train_sparse = csr_matrix(X_struct_train_scaled)
X_struct_test_sparse = csr_matrix(X_struct_test_scaled)

# ----------------------------
# Combine structured + text features
# ----------------------------
X_train_combined = hstack(
    [X_struct_train_sparse, X_text_train_tfidf],
    format="csr"
)

X_test_combined = hstack(
    [X_struct_test_sparse, X_text_test_tfidf],
    format="csr"
)

# ----------------------------
# Class weighting
# ----------------------------
sample_weights = compute_sample_weight(
    class_weight={0: 1.2, 1: 1},
    y=y_train
)

# ----------------------------
# Train LightGBM model
# ----------------------------
model = lgb.LGBMClassifier(
    boosting_type="gbdt",
    objective="binary",
    learning_rate=0.05,
    max_depth=5,
    n_estimators=300,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    force_col_wise=True,
    random_state=42
)

model.fit(
    X_train_combined,
    y_train,
    sample_weight=sample_weights,
    eval_set=[(X_test_combined, y_test)],
    eval_metric="auc"
)

# ----------------------------
# Save artifacts
# ----------------------------
joblib.dump(model, "Z:\\phishing-url-detection\\models\\lgbm_char_ngram_model.pkl")
joblib.dump(tfidf, "Z:\\phishing-url-detection\\models\\tfidf_vectorizer.pkl")
joblib.dump(scaler, "Z:\\phishing-url-detection\\models\\structured_scaler.pkl")

print("Model, TF-IDF vectorizer, and scaler saved successfully!")

# ----------------------------
# Evaluate
# ----------------------------
y_prob = model.predict_proba(X_test_combined)[:, 1]
threshold = 0.7
y_pred = (y_prob >= threshold).astype(int)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))
