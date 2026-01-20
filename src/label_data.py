# import pandas as pd

# # Load lowercase PhishTank dataset
# file_path = "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\top1m_trusted_clean_lower.csv"
# df = pd.read_csv(file_path)

# # Add label column (0 = trusted)
# df['label'] = 0

# # Preview result
# print(df.head())

# # Save labeled dataset
# df.to_csv("C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\top1m_trusted_labeled.csv", index=False)

# print("Top1M Trusted dataset labeled successfully.")

import pandas as pd

# Load raw dataset (contains original labels)
raw_path = "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\raw\\malicious_benign.csv"
raw_df = pd.read_csv(raw_path)

# Load cleaned lowercase dataset (URLs only)
clean_path = "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\malicious_benign_clean_lower.csv"
clean_df = pd.read_csv(clean_path)

# 🔍 Inspect columns in raw dataset
print("Raw dataset columns:")
print(raw_df.columns)

# ⚠️ Replace these column names if different in your dataset
RAW_URL_COL = 'url'
RAW_LABEL_COL = 'label'   # example: 'phish', 'adult', 'benign'

# Normalize raw URLs to lowercase to match cleaned dataset
raw_df[RAW_URL_COL] = raw_df[RAW_URL_COL].str.lower()

# Map categories to binary labels
label_map = {
    'phish': 1,
    'adult': 1,
    'benign': 0
}

raw_df['label'] = raw_df[RAW_LABEL_COL].map(label_map)

# Keep only necessary columns
raw_labeled = raw_df[[RAW_URL_COL, 'label']]

# Merge labels into cleaned dataset
labeled_df = clean_df.merge(
    raw_labeled,
    left_on='url',
    right_on=RAW_URL_COL,
    how='left'
)

# Drop duplicate URL column if created
labeled_df = labeled_df[['url', 'label']]

# Check for missing labels
missing_labels = labeled_df['label'].isna().sum()
print(f"Missing labels after merge: {missing_labels}")

# Remove rows without labels (safety step)
labeled_df = labeled_df.dropna()

# Convert label column to integer
labeled_df['label'] = labeled_df['label'].astype(int)

# Preview result
print(labeled_df.head())

# Save labeled dataset
labeled_df.to_csv(
    "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("Malicious/benign cleaned dataset labeled successfully.")
