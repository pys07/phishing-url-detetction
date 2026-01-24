import pandas as pd

# Load dataset with existing features
file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"  # last saved file
df = pd.read_csv(file_path)

# Add numeric character count feature
df['numeric_count'] = df['url'].str.count(r'\d')


# Preview
print(df.head())

# Save updated dataset
df.to_csv(
    "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("Numeric count feature added successfully.")