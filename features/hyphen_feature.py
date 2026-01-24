import pandas as pd

# Load dataset with existing features
file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"  # last saved file
df = pd.read_csv(file_path)

# Count hyphens in each URL
df['hyphen_count'] = df['url'].str.count(r'-')

# Preview
print(df.head())

# Save updated dataset
df.to_csv(
    "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("hyphen_count feature added successfully.")

# import matplotlib.pyplot as plt

# phish = df[df['label'] == 1]['hyphen_count']
# legit = df[df['label'] == 0]['hyphen_count']

# plt.figure()
# plt.hist(phish, bins=30, alpha=0.7, label='Phishing')
# plt.hist(legit, bins=30, alpha=0.7, label='Legitimate')
# plt.xlabel("Number of hyphens in URL")
# plt.ylabel("Frequency")
# plt.legend()
# plt.title("Hyphen Count Distribution: Phishing vs Legitimate")
# plt.show()
