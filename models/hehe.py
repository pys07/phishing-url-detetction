import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\test_data_deduped.csv"
df = pd.read_csv(file_path)

# Structured features
structured_features = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "numeric_count",
    "special_char_count",
    "is_unusual_tld",
    "nsfw_flag"
]

X_struct = df[structured_features]
X_text = df["url"].str.lower()
y = df["label"]

# Train/Test split
X_struct_train, X_struct_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_struct, X_text, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------------------
# TF-IDF Vectorizer
# ----------------------------
tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=50000)
tfidf.fit(X_text_train)

# Save TF-IDF vectorizer
joblib.dump(tfidf, "Z:\\phishing-url-detetction\\models\\tfidf_vectorizer.pkl")

# ----------------------------
# Standard Scaler
# ----------------------------
scaler = StandardScaler()
scaler.fit(X_struct_train)

# Save scaler
joblib.dump(scaler, "Z:\\phishing-url-detetction\\models\\scaler.pkl")

print("TF-IDF and Scaler trained and saved successfully.")
