import pandas as pd

# Load raw Top1M trusted URLs dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv"
df = pd.read_csv(file_path)

# -------------------------------
# Step 1: Inspect columns
print("Columns in dataset:")
print(df.columns)

# -------------------------------
# Step 2: Clean only the URL column
# Replace 'url' below with actual column name if different
df['url'] = df['url'].str.rstrip(r'[^a-zA-Z0-9]')

# -------------------------------
# Step 3: Preview cleaned data
print("\nCleaned URL column preview:")
print(df[['url']].head())

# -------------------------------
# Step 4: Save cleaned dataset (keeping all other columns intact)
df.to_csv("Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv", index=False)

print("\n dataset saved successfully with cleaned URLs.")
