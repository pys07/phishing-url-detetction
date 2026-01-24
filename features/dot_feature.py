import pandas as pd

# Load dataset with url_length
file_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv"
df = pd.read_csv(file_path)

# Count number of dots in each URL
df['dot_count'] = df['url'].str.count(r'\.')

# Preview
print(df.head())

# Save updated dataset
df.to_csv(
    "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_labeled.csv",
    index=False
)

print("dot_count feature added successfully.")

# import matplotlib.pyplot as plt

# phish = df[df['label'] == 1]['dot_count']
# legit = df[df['label'] == 0]['dot_count']

# plt.figure()
# plt.hist(phish, bins=30, alpha=0.7, label='Phishing')
# plt.hist(legit, bins=30, alpha=0.7, label='Legitimate')
# plt.xlabel("Number of dots in URL")
# plt.ylabel("Frequency")
# plt.legend()
# plt.title("Dot Count Distribution: Phishing vs Legitimate")
# plt.show()
