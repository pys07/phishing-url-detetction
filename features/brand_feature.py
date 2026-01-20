BRANDS = [
    "google", "gmail", "facebook", "instagram", "whatsapp",
    "paypal", "amazon", "apple", "microsoft", "outlook",
    "netflix", "linkedin", "twitter", "github", "bank",
    "secure", "login"
]

from urllib.parse import urlparse

def extract_domain(url):
    try:
        domain = urlparse(url).netloc.lower()
        domain = domain.replace("www.", "")
        return domain.split(":")[0]
    except:
        return ""

from difflib import SequenceMatcher

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def brand_features(domain, brands, threshold=0.75):
    max_sim = 0.0
    for brand in brands:
        sim = similarity(domain, brand)
        max_sim = max(max_sim, sim)
    is_typo = 1 if (max_sim >= threshold and domain not in brands) else 0
    return max_sim, is_typo

import pandas as pd

# Load dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\all_urls_with_misspelling_flag.csv"
df = pd.read_csv(file_path)

# Extract domain
df["domain"] = df["url"].apply(extract_domain)

# Apply brand features
df[["brand_similarity_score", "is_brand_typo"]] = df["domain"].apply(
    lambda d: pd.Series(brand_features(d, BRANDS))
)

# Preview
print(df[["url", "domain", "brand_similarity_score", "is_brand_typo"]].head(10))

# Save
df.to_csv(
    "Z:\\phishing-url-detetction\\data\\processed\\all_urls_with_brand_features.csv",
    index=False
)

print("Brand-aware typosquatting features added successfully.")
