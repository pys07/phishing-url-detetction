import pandas as pd

# Load deduplicated dataset
file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"
df = pd.read_csv(file_path)

# Create url_length feature
df['url_length'] = df['url'].str.len()

# Preview
print(df.head())

# Save updated dataset
df.to_csv(
    "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("url_length feature added successfully.")

# import matplotlib.pyplot as plt

# # Separate classes
# phish = df[df['label'] == 1]['url_length']
# legit = df[df['label'] == 0]['url_length']

# # Plot histograms
# plt.figure()
# plt.hist(phish, bins=50, alpha=0.7, label='Phishing')
# plt.hist(legit, bins=50, alpha=0.7, label='Legitimate')
# plt.xlabel("URL Length")
# plt.ylabel("Frequency")
# plt.legend()
# plt.title("URL Length Distribution: Phishing vs Legitimate")
# plt.show()
