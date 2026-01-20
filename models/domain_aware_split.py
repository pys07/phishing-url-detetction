import pandas as pd
from urllib.parse import urlparse

# Load dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\all_urls_deduped.csv"
df = pd.read_csv(file_path)

def extract_domain(url):
    try:
        return urlparse(url).netloc.lower()
    except:
        return ""

df["domain"] = df["url"].apply(extract_domain)

print("Unique domains:", df["domain"].nunique())

from sklearn.model_selection import GroupShuffleSplit

features = [
    "url_length", "dot_count", "hyphen_count",
    "numeric_count", "special_char_count",
    "is_unusual_tld", "nsfw_flag"
]

X = df[features]
y = df["label"]
groups = df["domain"]

gss = GroupShuffleSplit(test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test  = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test  = y.iloc[test_idx]

print("Train size:", len(X_train))
print("Test size :", len(X_test))

