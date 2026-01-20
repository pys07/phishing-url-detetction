import pandas as pd
from Levenshtein import distance as lev_dist
from urllib.parse import urlparse

# -------------------------------
# Step 1: Load datasets
urls_file = "Z:\\phishing-url-detetction\\data\\processed\\all_urls_with_nsfw_flag.csv"
trusted_file = "Z:\\phishing-url-detetction\\data\\processed\\top1m_trusted_clean_lower.csv"

df = pd.read_csv(urls_file)
trusted_df = pd.read_csv(trusted_file)

# Create a set of trusted domains for fast lookup
trusted_domains = set()
for url in trusted_df['url']:
    domain = urlparse(url).netloc.lower()
    trusted_domains.add(domain)

# -------------------------------
# Step 2: Extract domains from dataset URLs
def extract_domain(url):
    try:
        return urlparse(url).netloc.lower()
    except:
        return ''

df['domain'] = df['clean_url'].apply(extract_domain)

# -------------------------------
# Step 3: Create misspelling flag
def is_misspelled(domain, trusted_domains, threshold=1):
    if domain in trusted_domains:
        return 0
    # Compare against top trusted domains for small typos
    for t in trusted_domains:
        if abs(len(domain)-len(t)) <= threshold:
            if lev_dist(domain, t) <= threshold:
                return 1
    return 0

# Warning: slow if trusted_domains is very large; consider limiting to top N for efficiency
top_n_trusted = list(trusted_domains)[:5000]  # adjust N as needed for speed
df['misspelling_flag'] = df['domain'].apply(lambda d: is_misspelled(d, top_n_trusted))

# -------------------------------
# Step 4: Preview
print(df[['url', 'domain', 'misspelling_flag']].head(10))

# -------------------------------
# Step 5: Save updated dataset
df.to_csv("Z:\\phishing-url-detetction\\data\\processed\\all_urls_with_misspelling_flag.csv", index=False)
print("\nDataset with misspelling_flag saved successfully.")
