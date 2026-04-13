import pandas as pd

# Load cleaned dataset
file_path = "Z:\\phishing-url-detection\\data\\processed\\test_data_deduped.csv"
df = pd.read_csv(file_path)

# Convert URLs to lowercase
df['url'] = df['url'].str.lower()

# Preview result

print(df.head())

# Save updated file
df.to_csv("Z:\\phishing-url-detection\\data\\processed\\test_data_deduped.csv", index=False)

print("Lowercase conversion completed for test_data_deduped dataset.")