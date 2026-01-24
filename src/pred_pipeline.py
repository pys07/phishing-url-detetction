# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.preprocessing import StandardScaler
# from scipy.sparse import hstack, csr_matrix
# import lightgbm as lgb
# import joblib

# # ----------------------------
# # Load trained objects
# # ----------------------------
# model = joblib.load("Z:\\phishing-url-detetction\\models\\lgbm_char_ngram_model.pkl")
# tfidf = joblib.load("Z:\\phishing-url-detetction\\models\\tfidf_vectorizer.pkl")
# scaler = joblib.load("Z:\\phishing-url-detetction\\models\\scaler.pkl")

# # ----------------------------
# # Structured features list
# # ----------------------------
# structured_features = [
#     "url_length",
#     "dot_count",
#     "hyphen_count",
#     "numeric_count",
#     "special_char_count",
#     "is_unusual_tld",
#     "nsfw_flag"
# ]

# # ----------------------------
# # Feature extraction functions
# # ----------------------------
# import re
# import tldextract

# def extract_structured_features(urls):
#     data = []
#     for url in urls:
#         # basic cleanup
#         url = str(url).lower().strip()
#         url_length = len(url)
#         dot_count = url.count('.')
#         hyphen_count = url.count('-')
#         numeric_count = sum(c.isdigit() for c in url)
#         special_char_count = sum(not c.isalnum() and c not in ['.', '-'] for c in url)
        
#         # TLD features
#         tld_info = tldextract.extract(url)
#         tld = tld_info.suffix
#         is_unusual_tld = int(tld not in ['com','org','net','edu','gov','in','co'])  # simple example
        
#         # NSFW flag (placeholder: list of keywords)
#         nsfw_keywords = ['porn','sex','xxx','adult']
#         nsfw_flag = int(any(word in url for word in nsfw_keywords))
        
#         data.append([
#             url_length,
#             dot_count,
#             hyphen_count,
#             numeric_count,
#             special_char_count,
#             is_unusual_tld,
#             nsfw_flag
#         ])
#     return pd.DataFrame(data, columns=structured_features)

# # ----------------------------
# # Prediction function
# # ----------------------------
# def predict_phishing(urls, threshold=0.65):
#     # Extract structured features
#     X_struct = extract_structured_features(urls)
#     X_struct_scaled = scaler.transform(X_struct)
    
#     # TF-IDF char n-grams
#     X_text_tfidf = tfidf.transform(urls)
    
#     # Combine
#     X_combined = hstack([csr_matrix(X_struct_scaled), X_text_tfidf])
    
#     # Predict probabilities
#     y_prob = model.predict_proba(X_combined)[:,1]
#     y_pred = (y_prob >= threshold).astype(int)
    
#     return pd.DataFrame({
#         "url": urls,
#         "phishing_prob": y_prob,
#         "predicted_label": y_pred
#     })

# # ----------------------------
# # Example usage
# # ----------------------------
# if __name__ == "__main__":
#     test_urls = [
#         "http://secure-login-bank.com",
#         "http://iheartass.blogspot.dk",
#         "https://www.google.com"
#     ]
    
#     results = predict_phishing(test_urls)
#     print(results)

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import joblib
import tldextract
import os
from tqdm import tqdm 

# ----------------------------
# Load trained objects
# ----------------------------
model = joblib.load("Z:\\phishing-url-detection\\models\\lgbm_char_ngram_model.pkl")
tfidf = joblib.load("Z:\\phishing-url-detection\\models\\tfidf_vectorizer.pkl")
scaler = joblib.load("Z:\\phishing-url-detection\\models\\structured_scaler.pkl")

# ----------------------------
# Structured features
# ----------------------------
structured_features = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "numeric_count",
    "special_char_count",
    "is_unusual_tld",
    "nsfw_flag"
]


# ----------------------------
# Feature extraction
# ----------------------------
def extract_structured_features(urls):
    data = []
    nsfw_keywords = ['porn','sex','xxx','adult']

    for url in urls:
        url = str(url).lower().strip()

        url_length = len(url)
        dot_count = url.count('.')
        hyphen_count = url.count('-')
        numeric_count = sum(c.isdigit() for c in url)
        special_char_count = sum(
            not c.isalnum() and c not in ['.', '-'] for c in url
        )

        tld = tldextract.extract(url).suffix
        is_unusual_tld = int(tld not in ['com','org','net','edu','gov','in','co'])

        nsfw_flag = int(any(word in url for word in nsfw_keywords))

        data.append([
            url_length,
            dot_count,
            hyphen_count,
            numeric_count,
            special_char_count,
            is_unusual_tld,
            nsfw_flag
        ])

    return pd.DataFrame(data, columns=structured_features)



# ----------------------------
# Predict chunk
# ----------------------------
def predict_chunk(url_chunk, threshold=0.75):
    X_struct = extract_structured_features(url_chunk)
    X_struct_scaled = scaler.transform(X_struct)
    X_text_tfidf = tfidf.transform(url_chunk)
    X_combined = hstack([csr_matrix(X_struct_scaled), X_text_tfidf])
    
    y_prob = model.predict_proba(X_combined)[:,1]
    y_pred = (y_prob >= threshold).astype(int)
    
    return pd.DataFrame({
        "url": url_chunk,
        "phishing_prob": y_prob,
        "predicted_label": y_pred
    })
    

# ----------------------------
# Batch CSV prediction (chunked)
# ----------------------------
def predict_from_csv(input_csv, output_csv, url_column='url', chunk_size=5000, threshold=0.65):
    if not os.path.exists(input_csv):
        print(f"File not found: {input_csv}")
        return
    
    first_chunk = True
    for chunk in tqdm(pd.read_csv(input_csv, chunksize=chunk_size), desc="Processing chunks"):
        if url_column not in chunk.columns:
            print(f"Column '{url_column}' not found in CSV")
            return
    
        urls = chunk[url_column].tolist()
        results_chunk = predict_chunk(urls, threshold)
    
        # Append to CSV
        if first_chunk:
            results_chunk.to_csv(output_csv, index=False, mode='w')
            first_chunk = False
        else:
            results_chunk.to_csv(output_csv, index=False, header=False, mode='a')
        
            print(f"Processed {len(urls)} URLs")
        
        print(f"\nAll predictions saved to: {output_csv}")


if __name__ == "__main__":
    input_csv_path = "Z:\\phishing-url-detection\\data\\raw\\malicious_benign.csv"
    output_csv_path = "Z:\\phishing-url-detection\\data\\processed\\malicious_benign_predictions.csv"
    
    predict_from_csv(input_csv_path, output_csv_path, chunk_size=5000)
    


