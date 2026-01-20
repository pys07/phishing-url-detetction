import pandas as pd

# Load dataset with existing features
file_path = "Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv"  # last saved file
df = pd.read_csv(file_path)

# Define common TLDs
common_tlds = ['.com', '.org', '.net', '.edu', '.gov', '.mil', '.int']

# Extract TLD from each URL
# Remove trailing ^ or whitespace or other non-alphanumeric chars
df['clean_url'] = df['url'].str.rstrip(r'[^a-zA-Z0-9]')

df['tld'] = df['clean_url'].str.extract(r'\.([a-zA-Z]{2,})$')[0].str.lower()

# Flag unusual TLDs
df['is_unusual_tld'] = (~df['tld'].isin([tld.strip('.') for tld in common_tlds])).astype(int)

# Preview
print(df.head())

# Save updated dataset
df.to_csv("Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv", index=False)
print("\nDataset with is_unusual_tld saved successfully.")