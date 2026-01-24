import pandas as pd

# Load dataset with existing features
file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"  # last saved file
df = pd.read_csv(file_path)

special_chars = r'[@?_=/%&$!]'

# Count special characters in each URL
df['special_char_count'] = df['url'].str.count(special_chars)

# Preview
print(df.head())

df.to_csv("Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv", index=False)
print("\nDataset with special_char_count saved successfully.")