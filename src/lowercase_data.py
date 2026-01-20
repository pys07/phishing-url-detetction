import pandas as pd

# Load cleaned dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv"
df = pd.read_csv(file_path)

# Convert URLs to lowercase
df['url'] = df['url'].str.lower()

# Preview result

print(df.head())

# Save updated file
df.to_csv("Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv", index=False)

print("Lowercase conversion completed for new_url_labeled dataset.")