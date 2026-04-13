import re
import pandas as pd

# Load dataset with existing features
file_path = "Z:\\phishing-url-detection\\data\\processed\\test_data_deduped.csv"  # last saved file
df = pd.read_csv(file_path)

# Step 2: Define NSFW words
nsfw_words = [
    'sex', 'porn', 'xxx', 'adult', 'hot', 'nude', 'erotic', 'playboy', 'cams', 'tits', 'dic', 'dick'
]

pattern = '|'.join(nsfw_words)
df['nsfw_flag'] = df['url'].apply(lambda x: int(bool(re.search(pattern, x))))

# Preview
print(df.head())

df.to_csv("Z:\\phishing-url-detection\\data\\processed\\test_data_deduped.csv", index=False)
print("\nDataset with nsfw_flag saved successfully.")