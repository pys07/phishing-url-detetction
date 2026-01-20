import pandas as pd

# Load labeled datasets
phish_df = pd.read_csv("C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\phishtank_labeled.csv")
mal_df   = pd.read_csv("C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\malicious_benign_labeled.csv")
trust_df = pd.read_csv("C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\top1m_trusted_labeled.csv")

# Combine all datasets
merged_df = pd.concat([phish_df, mal_df, trust_df], ignore_index=True)

# Shuffle rows
merged_df = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Basic checks
print("Merged dataset shape:", merged_df.shape)
print("\nLabel distribution:")
print(merged_df['label'].value_counts())

# Save merged dataset
merged_df.to_csv("C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\all_urls_merged.csv", index=False)

print("\nAll datasets merged successfully.")
