import pandas as pd
import tldextract

file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"
df = pd.read_csv(file_path)

# Define common TLDs (suffixes, not dotted)
common_tlds = {
    "com", "org", "net", "edu", "gov", "mil", "int", "in", "co"
}

def extract_tld(url):
    ext = tldextract.extract(str(url))
    return ext.suffix.lower() if ext.suffix else None

df["tld"] = df["url"].apply(extract_tld)

df["is_unusual_tld"] = (~df["tld"].isin(common_tlds)).astype(int)

print(df[["url", "tld", "is_unusual_tld"]].head())

df.to_csv(
    "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("\nDataset with is_unusual_tld saved successfully.")
