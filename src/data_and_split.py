import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
file_path = "C:\\Users\\Payal\\Desktop\\phishing-url-detetction\\data\\processed\\all_urls_with_length_and_dots.csv"
df = pd.read_csv(file_path)

# Features and label
X = df[['url_length', 'dot_count']]
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

from sklearn.linear_model import LogisticRegression

# Initialize model
model = LogisticRegression(max_iter=1000)

# Train
model.fit(X_train, y_train)

print("Model training completed.")

from sklearn.metrics import classification_report, confusion_matrix

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Detailed metrics
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
