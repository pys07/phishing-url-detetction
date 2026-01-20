import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Load the dataset with the new feature
file_path = "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\all_urls_with_length_dots_hyphens_numeric.csv"
df = pd.read_csv(file_path)

# Features & target
X = df[['url_length', 'dot_count', 'hyphen_count', 'numeric_count']]
y = df['label']

# Split data: 80% train, 20% test (test untouched)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Combine X_train and y_train for rebalancing
train_df = X_train.copy()
train_df['label'] = y_train.values

# Separate classes
legit = train_df[train_df['label'] == 0]
phish = train_df[train_df['label'] == 1]

# Undersample phishing to match legit count
phish_undersampled = phish.sample(n=len(legit), random_state=42)

# Combine back & shuffle
balanced_train_df = pd.concat([legit, phish_undersampled]).sample(frac=1, random_state=42)

# Split back
X_train_bal = balanced_train_df[['url_length', 'dot_count', 'hyphen_count', 'numeric_count']]
y_train_bal = balanced_train_df['label']

# Train Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_bal, y_train_bal)

# Predictions
y_pred = lr.predict(X_test)
y_prob = lr.predict_proba(X_test)[:, 1]

# Evaluate
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X_train_bal.columns,
    'coefficient': lr.coef_[0]
})
print("\nFeature Coefficients:\n", feature_importance)

# Save updated dataset with numeric_count
df.to_csv("data/processed/all_urls_with_length_dots_hyphens_numeric.csv", index=False)
print("\nDataset with numeric_count saved successfully.")
