import pandas as pd

# Load merged dataset
file_path = "Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv"
df = pd.read_csv(file_path)

# Initial count
initial_count = len(df)
print("Initial number of rows:", initial_count)

# Remove duplicate URLs
df_dedup = df.drop_duplicates(subset='url')

# Final count
final_count = len(df_dedup)
print("Final number of rows:", final_count)

# Number of duplicates removed
print("Duplicates removed:", initial_count - final_count)

# Save deduplicated dataset
df_dedup.to_csv(
    "Z:\\phishing-url-detetction\\data\\processed\\new_url_labeled.csv",
    index=False
)

print("\nDeduplicated dataset saved successfully.")
